#include "linalg/backend_factory.hpp"
#include "cli.hpp"
#include "execution.hpp"
#include "gw/gw.hpp"
#include "io.hpp"
#include "memory_footprint.hpp"
#include "mpi_context.hpp"
#include "hdf5_input.hpp"
#include "profiling.hpp"
#include "types.hpp"

#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

template <typename Phase>
bool run_collective_phase(const gw::MpiContext& mpi, Phase phase) {
    // A setup or output phase can fail on just one rank. Every rank still
    // enters this status reduction before proceeding or returning.
    bool failed = false;
    try {
        failed = !phase();
    } catch (const std::exception& ex) {
        std::cerr << "Rank " << mpi.rank() << ": " << ex.what() << '\n';
        failed = true;
    }
    return !mpi.any_failed(failed);
}

int run(int argc, char** argv, const gw::MpiContext& mpi) {
    gw::Cli cli;
    if (!run_collective_phase(mpi, [&] {
        cli = gw::parse_cli(argc, argv);
        return true;
    })) {
        return EXIT_FAILURE;
    }
    if (mpi.any_failed(cli.help)) {
        if (mpi.root()) {
            gw::print_usage(argv[0]);
        }
        return EXIT_SUCCESS;
    }
    std::ofstream log_file;
    std::unique_ptr<gw::CoutTee> cout_tee;
    gw::GwInput input;
    gw::GwSettings settings;
    double read_input_seconds = 0.0;
    if (!run_collective_phase(mpi, [&] {
        if (mpi.root()) {
            std::filesystem::create_directories(cli.output_dir);
            const std::string log_path = gw::join_path(cli.output_dir, "gw.out");
            log_file.open(log_path);
            if (!log_file) {
                throw std::runtime_error("Could not open log file: " + log_path);
            }
            cout_tee = std::make_unique<gw::CoutTee>(log_file);
        }

        if (mpi.root()) {
            std::cout << "\n--- Begin of C++20 G0W0 Calculation ---\n";
            std::cout << "Loading data from: " << cli.input_dir << '\n';
        }

        const auto read_input_start = gw::ProfilingClock::now();
        input = gw::read_gw_input_hdf5(gw::join_path(cli.input_dir, "gw_input.h5"));
        read_input_seconds = gw::elapsed_seconds(read_input_start, gw::ProfilingClock::now());

        const std::size_t nmo = input.mo_energy.size();
        const std::size_t nvirt = nmo - input.nocc;
        const std::size_t n_ph = gw::checked_product({input.nocc, nvirt});

        if (mpi.root()) {
            std::cout << "  - Vxc MO basis shape: (" << input.vxc_mo.rows() << ", " << input.vxc_mo.cols() << ")\n";
            std::cout << "  - Fermi energy (eV): " << input.fermi_energy * gw::kHartreeToEv << '\n';
            std::cout << "  - Number of occupied orbitals: " << input.nocc << '\n';
            std::cout << "  - Number of virtual orbitals: " << nvirt << '\n';
            std::cout << "  - Number of MOs: " << nmo << '\n';
            std::cout << "  - Number of particle-hole states: " << n_ph << '\n';
            std::cout << "  - ERI MO shape: (" << input.eri_mo.dim0() << ", " << input.eri_mo.dim1() << ", "
                      << input.eri_mo.dim2() << ", " << input.eri_mo.dim3() << ")\n";
        }

        settings.linalg_backend = gw::make_local_linalg_backend(cli);

        settings.num_freq_points_total = cli.freq_points;
        settings.num_pade_params = cli.pade_params;
        settings.eta = cli.eta;
        settings.contraction_panel_size = cli.contraction_panel_size;
        if (cli.selected_state_1based.has_value()) {
            if (*cli.selected_state_1based > nmo) {
                throw std::runtime_error("--state exceeds the number of orbitals");
            }
            settings.selected_state_0based = *cli.selected_state_1based - 1;
        } else {
            settings.selected_state_0based.reset();
        }

        settings.execution.frequency_parallel_mode = gw::choose_frequency_parallel_mode(cli, mpi);
        settings.execution.mpi_rank = static_cast<std::size_t>(mpi.rank());
        settings.execution.mpi_size = static_cast<std::size_t>(mpi.size());
        settings.execution.mpi_local_rank = static_cast<std::size_t>(mpi.local_rank());
        settings.execution.mpi_local_size = static_cast<std::size_t>(mpi.local_size());
        settings.execution.tasks_per_gpu = cli.tasks_per_gpu;
        settings.execution.openmp_kernel_loops = gw::choose_openmp_kernel_loops(cli, settings.execution.frequency_parallel_mode);
        settings.execution.openmp_frequency_parallel = settings.execution.frequency_parallel_mode == gw::FrequencyParallelMode::OpenMP;
        settings.execution.frequency_workspace_replicas = gw::frequency_workspace_replicas(settings.execution.frequency_parallel_mode);
        gw::configure_scalapack_frequency_groups(settings.execution, cli);
        gw::validate_backend_for_execution(*settings.linalg_backend, settings.execution);
        gw::validate_mpi_execution(settings.execution);

        if (cli.print_memory_footprint && mpi.root()) {
            const gw::MemoryFootprint footprint = gw::estimate_memory_footprint(input, settings);
            gw::print_memory_footprint_report(footprint);
        }

        return true;
    })) {
        return EXIT_FAILURE;
    }

    gw::GwResult result;
    try {
        result = gw::run_g0w0(input, settings);
    } catch (const std::exception& ex) {
        // At this point peers may already be inside a screening collective
        // or the result reduction. A new status reduction could deadlock.
        std::cerr << "Rank " << mpi.rank() << ": " << ex.what() << std::endl;
        if (mpi.enabled()) {
            mpi.abort(EXIT_FAILURE);
        }
        return EXIT_FAILURE;
    }

    const bool success = run_collective_phase(mpi, [&] {
        if (!mpi.root()) {
            return true;
        }

        std::vector<std::size_t> states;
        if (settings.selected_state_0based) {
            states.push_back(*settings.selected_state_0based);
        } else {
            states.resize(input.mo_energy.size());
            std::iota(states.begin(), states.end(), 0U);
        }
        std::vector<gw::Complex> state_sigma(result.omegas.size());
        gw::GwTimings timings = result.timings;
        const auto output_pade_start = gw::ProfilingClock::now();
        for (const auto state : states) {
            // Keep the historical filenames for single-state runs and the first orbital.
            const std::string suffix = settings.selected_state_0based || state == 0
                ? "" : "_state_" + std::to_string(state + 1);
            gw::output_self_energy_before_pade(gw::join_path(cli.output_dir, "E_c_before_Pade" + suffix + ".out"),
                                               result.sigma_c_im_points, state);
            for (std::size_t f = 0; f < result.omegas.size(); ++f) {
                state_sigma[f] = result.sigma_c_im_points(state, f);
            }
            gw::output_self_energy_after_pade(gw::join_path(cli.output_dir, "E_c" + suffix + ".out"),
                                              state_sigma, result.omegas, settings.num_pade_params,
                                              19836, input.fermi_energy);
        }
        timings.pade_seconds += gw::elapsed_seconds(output_pade_start, gw::ProfilingClock::now());

        gw::output_profiling_baseline(read_input_seconds, timings);

        std::cout << "\n--- G0W0 Calculation Summary ---\n";
        gw::output_final_energy_table(input.mo_energy, result.sigma_x, input.vxc_mo, result.qp_energy, states);
        bool qp_failed = false;
        for (const auto state : states) {
            if (!std::isfinite(result.qp_energy[state])) {
                qp_failed = true;
                std::cout << "QP iteration failed for orbital " << state + 1
                          << " (residual " << result.qp_residual[state] << " Ha)\n";
            }
        }
        std::cout << "\n--- End of C++20 G0W0 Calculation ---\n";
        std::cout.flush();
        const bool flushed = static_cast<bool>(std::cout);
        cout_tee.reset();
        log_file.close();
        if (!flushed || !log_file) {
            throw std::runtime_error("Could not write log file: " + gw::join_path(cli.output_dir, "gw.out"));
        }
        return !qp_failed;
    });
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace

int main(int argc, char** argv) {
    try {
        gw::MpiContext mpi(argc, argv);
        return run(argc, argv, mpi);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return EXIT_FAILURE;
    }
}
