#include <stdint.h>
#include <mpi.h>
#include <omp.h>
#include <cstdio>
#include <exception>
#include "data_loader.hpp"
#include "nn.hpp"

// Rank 0 = master (server). Ranks 1..N-1 = clients (organizations).
// Each client only ever trains on its own part of the training data.
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        printf("Run with: mpiexec -n 4 federated.exe\n");
        MPI_Finalize();
        return 1;
    }
    int clients = size - 1;

    try {
        auto trainRows = readCSV("data/KDDTrain+.txt");
        Encoder enc = fitEncoder(trainRows);   // shared feature format

        // Shuffle (same seed everywhere), then cut into one part per client
        std::vector<int> order(trainRows.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 split(7);
        std::shuffle(order.begin(), order.end(), split);

        Dataset local, test;
        if (rank == 0) {
            test = transform(readCSV("data/KDDTest+.txt"), enc);
        } else {
            std::vector<std::vector<std::string>> mine;
            for (size_t i = rank - 1; i < order.size(); i += clients)
                mine.push_back(trainRows[order[i]]);
            local = transform(mine, enc);
            printf("Client %d has %d private rows\n", rank, local.rows);
            fflush(stdout);
        }

        int cols = 38 + (int)(enc.cat[0].size() + enc.cat[1].size() + enc.cat[2].size());
        NeuralNet net(cols, 64);
        int n = (int)net.w.size();
        std::vector<float> send(n), sum(n);
        std::mt19937 gen(100 + rank);
        float myRows = (float)local.rows, totalRows = 0;   // master has 0 rows
        MPI_Reduce(&myRows, &totalRows, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

        FILE* csv = nullptr;
        if (rank == 0) {
            csv = fopen("results/federated.csv", "w");
            if (csv) fprintf(csv, "round,test_accuracy,time_seconds\n");
        }

        double total = 0;
        for (int round = 1; round <= 10; round++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();

            // 1. Master sends the global weights to everyone
            MPI_Bcast(net.w.data(), n, MPI_FLOAT, 0, MPI_COMM_WORLD);

            // 2. Each client trains on its own data
            if (rank != 0) net.trainEpoch(local, 64, 0.05f, gen);

            // 3. FedAvg: sum of (weights * rows), then divide by total rows
            for (int i = 0; i < n; i++) send[i] = net.w[i] * myRows;
            MPI_Reduce(send.data(), sum.data(), n, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

            if (rank == 0) {
                for (int i = 0; i < n; i++) net.w[i] = sum[i] / totalRows;
                double dt = MPI_Wtime() - t0;
                total += dt;
                float acc = net.accuracy(test);
                printf("Round %2d: global test %.2f%%, time %.2fs\n", round, acc, dt);
                fflush(stdout);
                if (csv) fprintf(csv, "%d,%.2f,%.4f\n", round, acc, dt);
            }
        }
        if (rank == 0) {
            printf("Total federated training time (%d clients): %.2fs\n", clients, total);
            if (csv) fclose(csv);

            // Keep every run for the speedup table and dashboard
            FILE* sp = fopen("results/speedup.csv", "a");
            if (sp) {
                fprintf(sp, "%d,%d,%.4f\n", clients, omp_get_max_threads(), total);
                fclose(sp);
            }
            printf("OpenMP threads per process: %d\n", omp_get_max_threads());
        }
    } catch (const std::exception& ex) {
        printf("Error: %s\n", ex.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
