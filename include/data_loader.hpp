#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Dataset {
    int rows = 0, cols = 0;
    std::vector<float> X;   // rows * cols, one row after another
    std::vector<float> y;   // 0 = normal, 1 = attack
};

// Learned from the training file only, then reused for the test file
struct Encoder {
    std::map<std::string, int> cat[3];   // protocol_type, service, flag
    std::vector<float> mn, mx;           // min/max of the 38 numeric features
};

inline std::vector<std::vector<std::string>> readCSV(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("File not found: " + path);
    std::vector<std::vector<std::string>> rows;
    std::string line, cell;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::vector<std::string> r;
        while (std::getline(ss, cell, ',')) r.push_back(cell);
        if (r.size() >= 42) rows.push_back(r);
    }
    return rows;
}

inline float numericValue(const std::string& s) {
    return std::log1p(std::stof(s));     // shrinks very large byte counts
}

inline bool isCategory(int col) { return col >= 1 && col <= 3; }

inline Encoder fitEncoder(const std::vector<std::vector<std::string>>& rows) {
    Encoder e;
    e.mn.assign(38, 1e30f);
    e.mx.assign(38, -1e30f);
    for (const auto& r : rows) {
        int n = 0;
        for (int c = 0; c < 41; c++) {
            if (isCategory(c)) {
                e.cat[c - 1].emplace(r[c], (int)e.cat[c - 1].size());
            } else {
                float v = numericValue(r[c]);
                e.mn[n] = std::min(e.mn[n], v);
                e.mx[n] = std::max(e.mx[n], v);
                n++;
            }
        }
    }
    return e;
}

inline Dataset transform(const std::vector<std::vector<std::string>>& rows,
                         const Encoder& e) {
    Dataset d;
    d.rows = (int)rows.size();
    d.cols = 38 + (int)(e.cat[0].size() + e.cat[1].size() + e.cat[2].size());
    d.X.assign((size_t)d.rows * d.cols, 0.0f);
    d.y.resize(d.rows);
    for (int i = 0; i < d.rows; i++) {
        const auto& r = rows[i];
        float* x = &d.X[(size_t)i * d.cols];
        int n = 0;
        for (int c = 0; c < 41; c++) {
            if (isCategory(c)) continue;
            float range = e.mx[n] - e.mn[n];
            float v = range > 0 ? (numericValue(r[c]) - e.mn[n]) / range : 0.0f;
            x[n] = std::min(1.0f, std::max(0.0f, v));
            n++;
        }
        int offset = 38;                  // one-hot part starts here
        for (int k = 0; k < 3; k++) {
            auto it = e.cat[k].find(r[k + 1]);
            if (it != e.cat[k].end()) x[offset + it->second] = 1.0f;
            offset += (int)e.cat[k].size();
        }
        d.y[i] = (r[41] == "normal") ? 0.0f : 1.0f;
    }
    return d;
}
