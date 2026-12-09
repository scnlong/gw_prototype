#include "cli.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace gw {

void print_usage(const char* exe) {
    std::cerr << "Usage: " << exe << " [options]\n"
              << "Options:\n"
              << "  --input-dir PATH             Directory containing gw_input.h5\n"
              << "  --freq-points N              Number of imaginary-frequency points [default: 200]\n"
              << "  --pade-params N              Number of Pade parameters [default: 16]\n"
              << "  --state N                    1-based orbital index to calculate [default: 5]\n"
              << "  --all-states                 Calculate all diagonal states and write per-orbital self-energy files\n"
              << "  --eta VALUE                  Infinitesimal broadening [default: 0.0]\n"
              << "  --linalg-backend NAME        reference, blas-lapack, scalapack, cosma, or cublas [default: blas-lapack]\n"
              << "  --frequency-parallel MODE    auto, serial, mpi, or openmp [default: auto]\n"
              << "  --kernel-parallel MODE       auto, serial, or openmp for local kernel loops [default: auto]\n"
              << "  --contraction-panel-size N   Number of (p,k) vectors batched in Sigma_c contraction [default: 32]\n"
              << "  --scalapack-ranks-per-group N  MPI ranks per ScaLAPACK communicator group for frequency batching [default: 4]\n"
              << "  --tasks-per-gpu N           Local-rank-to-GPU mapping block size for CUDA device backends [default: 4]\n"
              << "  --print-memory-footprint     Print an algorithmic memory estimate before running GW\n"
              << "  --output-dir PATH            Directory containing E_c_before_Pade.out, E_c.out, and gw.out\n"
              << "  --help                       Show this message\n";
}

namespace {

std::size_t parse_positive_count(const std::string& value, const std::string& option) {
    std::size_t count = 0;
    const auto* end = value.data() + value.size();
    const auto [next, error] = std::from_chars(value.data(), end, count);
    if (error != std::errc{} || next != end || count == 0) {
        throw std::runtime_error(option + " requires a positive integer");
    }
    return count;
}

} // namespace

Cli parse_cli(int argc, char** argv) {
    Cli cli;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + name);
            }
            return argv[++i];
        };
        if (arg == "--input-dir") {
            cli.input_dir = require_value(arg);
        } else if (arg == "--freq-points") {
            cli.freq_points = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--pade-params") {
            cli.pade_params = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--state") {
            cli.selected_state_1based = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--all-states") {
            cli.selected_state_1based.reset();
        } else if (arg == "--eta") {
            const auto value = require_value(arg);
            std::size_t end = 0;
            cli.eta = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(cli.eta) || cli.eta < 0.0) {
                throw std::runtime_error("--eta requires a finite nonnegative number");
            }
        } else if (arg == "--linalg-backend") {
            cli.linalg_backend = require_value(arg);
        } else if (arg == "--frequency-parallel") {
            cli.frequency_parallel = require_value(arg);
        } else if (arg == "--kernel-parallel") {
            cli.kernel_parallel = require_value(arg);
        } else if (arg == "--contraction-panel-size") {
            cli.contraction_panel_size = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--scalapack-ranks-per-group") {
            cli.scalapack_ranks_per_group = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--tasks-per-gpu") {
            cli.tasks_per_gpu = parse_positive_count(require_value(arg), arg);
        } else if (arg == "--print-memory-footprint") {
            cli.print_memory_footprint = true;
        } else if (arg == "--output-dir") {
            cli.output_dir = require_value(arg);
        } else if (arg == "--help" || arg == "-h") {
            cli.help = true;
            return cli;
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    if (cli.frequency_parallel != "auto" && cli.frequency_parallel != "serial" &&
        cli.frequency_parallel != "mpi" && cli.frequency_parallel != "openmp") {
        throw std::runtime_error("--frequency-parallel must be one of: auto, serial, mpi, openmp");
    }
    if (cli.kernel_parallel != "auto" && cli.kernel_parallel != "serial" &&
        cli.kernel_parallel != "openmp") {
        throw std::runtime_error("--kernel-parallel must be one of: auto, serial, openmp");
    }
    return cli;
}

std::string join_path(const std::string& dir, const std::string& file) {
    return (std::filesystem::path(dir) / file).string();
}

} // namespace gw
