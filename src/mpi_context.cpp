#include "mpi_context.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#ifdef GW_ENABLE_MPI
#include <mpi.h>
#endif

namespace gw {

MpiContext::MpiContext(int& argc, char**& argv) {
#ifdef GW_ENABLE_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) {
        throw std::runtime_error("MPI has already been finalized");
    }
    if (!initialized) {
        int provided = MPI_THREAD_SINGLE;
#ifdef GW_ENABLE_OPENMP
        // OpenMP teams do local numerical work. MPI calls stay on the
        // thread that initialized MPI, so FUNNELED is sufficient.
        constexpr int required = MPI_THREAD_FUNNELED;
#else
        constexpr int required = MPI_THREAD_SINGLE;
#endif
        if (MPI_Init_thread(&argc, &argv, required, &provided) != MPI_SUCCESS) {
            throw std::runtime_error("MPI_Init_thread failed");
        }
        owns_mpi_ = true;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);

    // A shared-memory communicator gives a node-local rank for CUDA device
    // selection. World ranks still determine frequency ownership.
    MPI_Comm local_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &local_comm);
    if (local_comm != MPI_COMM_NULL) {
        MPI_Comm_rank(local_comm, &local_rank_);
        MPI_Comm_size(local_comm, &local_size_);
        MPI_Comm_free(&local_comm);
    }
#else
    (void)argc;
    (void)argv;
#endif
}

MpiContext::~MpiContext() {
#ifdef GW_ENABLE_MPI
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (owns_mpi_ && !finalized) {
        MPI_Finalize();
    }
#endif
}

bool MpiContext::any_failed(bool local_failure) const {
#ifdef GW_ENABLE_MPI
    if (enabled()) {
        const int failed = local_failure;
        int any = 0;
        MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        return any != 0;
    }
#endif
    return local_failure;
}

void MpiContext::abort(int exit_code) const noexcept {
#ifdef GW_ENABLE_MPI
    MPI_Abort(MPI_COMM_WORLD, exit_code);
#endif
    std::exit(exit_code);
}

void validate_mpi_execution(const ExecutionPolicy& execution) {
    int rank = 0;
    int size = 1;
#ifdef GW_ENABLE_MPI
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        if (execution.openmp_kernel_loops || execution.frequency_parallel_mode == FrequencyParallelMode::OpenMP) {
            int provided = MPI_THREAD_SINGLE;
            MPI_Query_thread(&provided);
            if (provided < MPI_THREAD_FUNNELED) {
                throw std::runtime_error("OpenMP requires MPI_THREAD_FUNNELED or higher in an MPI session");
            }
        }
    }
#endif
    if (execution.mpi_rank != static_cast<std::size_t>(rank) ||
        execution.mpi_size != static_cast<std::size_t>(size) ||
        (execution.frequency_parallel_mode == FrequencyParallelMode::MPI && size < 2)) {
        throw std::runtime_error("MPI execution policy does not match an active MPI communicator");
    }
}

void mpi_allreduce_sum_in_place(std::vector<Complex>& values) {
#ifdef GW_ENABLE_MPI
    if (values.empty()) {
        return;
    }
#ifdef MPI_CXX_DOUBLE_COMPLEX
    const MPI_Datatype complex_datatype = MPI_CXX_DOUBLE_COMPLEX;
#else
    const MPI_Datatype complex_datatype = MPI_C_DOUBLE_COMPLEX;
#endif
    // The MPI count is an int. Chunking preserves the complete frequency
    // matrix when its flat element count exceeds INT_MAX.
    for (std::size_t offset = 0; offset < values.size();) {
        const auto count = std::min(values.size() - offset,
                                    static_cast<std::size_t>(std::numeric_limits<int>::max()));
        MPI_Allreduce(MPI_IN_PLACE, values.data() + offset, static_cast<int>(count),
                      complex_datatype, MPI_SUM, MPI_COMM_WORLD);
        offset += count;
    }
#else
    (void)values;
    throw std::runtime_error("MPI reduction requested in a non-MPI build");
#endif
}

void mpi_barrier() {
#ifdef GW_ENABLE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

} // namespace gw
