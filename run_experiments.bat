@echo off
set OMP_WAIT_POLICY=passive
g++ src\main_serial.cpp -o serial.exe -O2 -std=c++17 -Iinclude || exit /b 1
g++ src\main_federated.cpp -o federated.exe -O2 -std=c++17 -fopenmp -Iinclude -I"%MSMPI_INC%." "%MSMPI_LIB64%msmpi.lib" || exit /b 1
echo clients,threads,time_seconds> results\speedup.csv
serial.exe
set OMP_NUM_THREADS=1
echo ---- 1 client(s), 1 thread(s) ----
mpiexec -n 2 federated.exe
set OMP_NUM_THREADS=2
echo ---- 1 client(s), 2 thread(s) ----
mpiexec -n 2 federated.exe
set OMP_NUM_THREADS=4
echo ---- 1 client(s), 4 thread(s) ----
mpiexec -n 2 federated.exe
set OMP_NUM_THREADS=1
echo ---- 2 client(s), 1 thread(s) ----
mpiexec -n 3 federated.exe
set OMP_NUM_THREADS=2
echo ---- 2 client(s), 2 thread(s) ----
mpiexec -n 3 federated.exe
set OMP_NUM_THREADS=2
echo ---- 3 client(s), 2 thread(s) ----
mpiexec -n 4 federated.exe
set OMP_NUM_THREADS=1
echo ---- 3 client(s), 1 thread(s) ----
mpiexec -n 4 federated.exe
echo ---- SUMMARY ----
type results\speedup.csv
