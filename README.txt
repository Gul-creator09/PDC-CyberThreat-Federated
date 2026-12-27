Parallel Distributed AI for Collaborative Cyber Threat Detection

MEMBERS
  Rehab Gul        B23F0405AI126
  Umer Khan        B23F0645AI109
  Muhammad Zuhair  B23F0507AI120

REQUIREMENTS
  Windows, MinGW-w64 g++ (OpenMP), Microsoft MPI (runtime + SDK)
  Python with: pip install streamlit pandas

DATA
  data/KDDTrain+.txt and data/KDDTest+.txt (NSL-KDD)

COMPILE AND RUN (Command Prompt, from the project folder)
  Everything (compiles, then measures all configurations):
      run_experiments.bat

  Serial only:
      g++ src\main_serial.cpp -o serial.exe -O2 -std=c++17 -Iinclude
      serial.exe

  Federated (1 master + 3 clients):
      g++ src\main_federated.cpp -o federated.exe -O2 -std=c++17 -fopenmp -Iinclude -I"%MSMPI_INC%." "%MSMPI_LIB64%msmpi.lib"
      set OMP_NUM_THREADS=1
      mpiexec -n 4 federated.exe

  Dashboard (compile federated.exe first):
      python -m streamlit run dashboard\app.py

PARALLEL TECHNIQUES
  src/main_federated.cpp  MPI: MPI_Bcast (global weights), MPI_Reduce
                          (FedAvg weighted sum), MPI_Barrier, MPI_Wtime
  include/nn.hpp          OpenMP: parallel for over each mini-batch,
                          one gradient buffer per thread
  src/main_serial.cpp     Serial baseline (compiled without -fopenmp)
  include/data_loader.hpp Loading, one-hot encoding, scaling
