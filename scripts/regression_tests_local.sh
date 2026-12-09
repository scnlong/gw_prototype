#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(pwd)"
build_dir="${GW_REGRESSION_BUILD_DIR:-build-regression}"
cmake -S . -B "$build_dir" -C cmake_install.cmake \
  -DGW_TEST_MPI_LAUNCHER=mpirun \
  -DGW_TEST_MPI_RANKS="${GW_TEST_MPI_RANKS:-4}" \
  -DGW_TEST_MPI_NUMPROC_FLAG=-np

cmake --build "$build_dir" -j 4

cd "$build_dir"
log_path="$repo_dir/regression_tests.log"

: > "$log_path"

echo "[$(date)] build finished" | tee -a "$log_path"

ctest -L unit --no-tests=error --output-on-failure | tee -a "$log_path"

echo " " | tee -a "$log_path"
echo "== serial CPU ==" | tee -a "$log_path"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
ctest -L "serial" -LE "cuda|lapack|mpi|scalapack|cosma" -j1 --output-on-failure | tee -a "$log_path"

echo " " | tee -a "$log_path"
echo "== BLAS/LAPACK serial ==" | tee -a "$log_path"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
ctest -L "lapack"  -LE "scalapack" -j1 --output-on-failure | tee -a "$log_path"

echo " " | tee -a "$log_path"
echo "== MPI CPU ==" | tee -a "$log_path"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
ctest -L "mpi" -LE "cuda|scalapack|cosma" -j1 --output-on-failure | tee -a "$log_path"

echo " " | tee -a "$log_path"
echo "== SCALAPACK CPU ==" | tee -a "$log_path"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
ctest -L "mpi" -L "scalapack" -LE "cuda|cosma" -j1 --output-on-failure | tee -a "$log_path"
