#include <stdint.h>
#include <mpi.h>
#include <omp.h>
#include <cstdio>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    #pragma omp parallel
    printf("Process %d of %d, thread %d of %d\n",
           rank, size, omp_get_thread_num(), omp_get_num_threads());

    MPI_Finalize();
    return 0;
}