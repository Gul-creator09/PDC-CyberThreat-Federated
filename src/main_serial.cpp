#include <chrono>
#include <cstdio>
#include <exception>
#include "data_loader.hpp"
#include "nn.hpp"

int main() {
    try {
        auto trainRows = readCSV("data/KDDTrain+.txt");
        auto testRows  = readCSV("data/KDDTest+.txt");
        Encoder enc = fitEncoder(trainRows);
        Dataset train = transform(trainRows, enc);
        Dataset test  = transform(testRows, enc);

        NeuralNet net(train.cols, 64);
        std::mt19937 gen(1);
        double total = 0;
        for (int epoch = 1; epoch <= 10; epoch++) {
            auto t0 = std::chrono::steady_clock::now();
            net.trainEpoch(train, 64, 0.05f, gen);
            std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
            total += dt.count();
            printf("Epoch %2d: train %.2f%%, test %.2f%%, time %.2fs\n",
                   epoch, net.accuracy(train), net.accuracy(test), dt.count());
            fflush(stdout);
        }
        printf("Total serial training time: %.2fs\n", total);

        // 0 clients means serial run
        FILE* sp = fopen("results/speedup.csv", "a");
        if (sp) {
            fprintf(sp, "0,1,%.4f\n", total);
            fclose(sp);
        }
    } catch (const std::exception& ex) {
        printf("Error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
