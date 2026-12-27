#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "data_loader.hpp"

// Network: input -> hidden (ReLU) -> 1 output (sigmoid)
// All weights live in ONE vector, so MPI can average them easily later.
// Layout: [input-to-hidden][hidden bias][hidden-to-output][output bias]
struct NeuralNet {
    int in, hid;
    std::vector<float> w;

    NeuralNet(int in_, int hid_, unsigned seed = 42)
        : in(in_), hid(hid_), w((size_t)in_ * hid_ + 2 * hid_ + 1, 0.0f) {
        std::mt19937 gen(seed);
        std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / in));
        std::normal_distribution<float> d2(0.0f, std::sqrt(1.0f / hid));
        for (int i = 0; i < in * hid; i++) w[i] = d1(gen);
        for (int h = 0; h < hid; h++) w[in * hid + hid + h] = d2(gen);
    }

    // Returns the attack probability; h receives the hidden layer values
    float forward(const float* x, float* h) const {
        const float* b1 = &w[(size_t)in * hid];
        const float* w2 = b1 + hid;
        float out = w2[hid];
        for (int j = 0; j < hid; j++) {
            const float* wj = &w[(size_t)j * in];
            float s = b1[j];
            for (int i = 0; i < in; i++) s += wj[i] * x[i];
            h[j] = s > 0 ? s : 0.0f;
            out += w2[j] * h[j];
        }
        return 1.0f / (1.0f + std::exp(-out));
    }

    // Adds the gradient of one sample into g
    void backward(const float* x, float y, float* h, float* g) const {
        float err = forward(x, h) - y;
        const float* w2 = &w[(size_t)in * hid + hid];
        float* gb1 = g + (size_t)in * hid;
        float* gw2 = gb1 + hid;
        for (int j = 0; j < hid; j++) {
            gw2[j] += err * h[j];
            if (h[j] <= 0) continue;
            float d = err * w2[j];
            float* gj = g + (size_t)j * in;
            for (int i = 0; i < in; i++) gj[i] += d * x[i];
            gb1[j] += d;
        }
        gw2[hid] += err;
    }

    // One pass over the data using mini-batches
    void trainEpoch(const Dataset& d, int batch, float lr, std::mt19937& gen) {
        std::vector<int> order(d.rows);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), gen);
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        // Each thread gets its own buffers, so there is no race condition
        std::vector<std::vector<float>> g(threads, std::vector<float>(w.size()));
        std::vector<std::vector<float>> h(threads, std::vector<float>(hid));

        for (int start = 0; start < d.rows; start += batch) {
            int end = std::min(start + batch, d.rows);
            for (auto& v : g) std::fill(v.begin(), v.end(), 0.0f);

            #pragma omp parallel for schedule(static)
            for (int k = start; k < end; k++) {
                int t = 0;
#ifdef _OPENMP
                t = omp_get_thread_num();
#endif
                int r = order[k];
                backward(&d.X[(size_t)r * d.cols], d.y[r], h[t].data(), g[t].data());
            }

            // Combine the gradients of all threads and update the weights
            float step = lr / (end - start);
            for (const auto& v : g)
                for (size_t p = 0; p < w.size(); p++) w[p] -= step * v[p];
        }
    }

    float accuracy(const Dataset& d) const {
        std::vector<float> h(hid);
        int correct = 0;
        for (int r = 0; r < d.rows; r++) {
            float p = forward(&d.X[(size_t)r * d.cols], h.data());
            correct += ((p > 0.5f) == (d.y[r] > 0.5f));
        }
        return 100.0f * correct / d.rows;
    }
};
