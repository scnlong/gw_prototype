#include "io.hpp"
#include "gw/pade.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <streambuf>
#include <stdexcept>

namespace gw {
namespace {

std::ofstream open_output(const std::string& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Could not open output file: " + path);
    }
    return out;
}

void close_output(std::ofstream& out, const std::string& path) {
    out.close();
    if (!out) {
        throw std::runtime_error("Could not write output file: " + path);
    }
}

class TeeBuffer : public std::streambuf {
public:
    TeeBuffer(std::streambuf* first, std::streambuf* second) : first_(first), second_(second) {}

private:
    int overflow(int ch) override {
        if (ch == traits_type::eof()) {
            return traits_type::not_eof(ch);
        }
        const int first_result = first_->sputc(static_cast<char>(ch));
        const int second_result = second_->sputc(static_cast<char>(ch));
        if (first_result == traits_type::eof() || second_result == traits_type::eof()) {
            return traits_type::eof();
        }
        return ch;
    }

    int sync() override {
        const int first_result = first_->pubsync();
        const int second_result = second_->pubsync();
        return first_result == 0 && second_result == 0 ? 0 : -1;
    }

    std::streambuf* first_;
    std::streambuf* second_;
};

} // namespace

class CoutTee::Impl {
public:
    explicit Impl(std::ostream& log_stream) : tee_buffer_(std::cout.rdbuf(), log_stream.rdbuf()), old_buffer_(std::cout.rdbuf(&tee_buffer_)) {}

    ~Impl() {
        std::cout.rdbuf(old_buffer_);
    }

private:
    TeeBuffer tee_buffer_;
    std::streambuf* old_buffer_;
};

CoutTee::CoutTee(std::ostream& log_stream) : impl_(std::make_unique<Impl>(log_stream)) {}

CoutTee::~CoutTee() = default;

int read_int_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Could not open integer text file: " + path);
    }
    int value = 0;
    if (!(in >> value)) {
        throw std::runtime_error("Could not read integer from: " + path);
    }
    return value;
}

double read_double_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Could not open double text file: " + path);
    }
    double value = 0.0;
    if (!(in >> value)) {
        throw std::runtime_error("Could not read number from: " + path);
    }
    return value;
}

void output_frequency_grid(const std::string& path, const std::vector<double>& omegas, const std::vector<double>& weights) {
    if (omegas.size() != weights.size()) {
        throw std::invalid_argument("Frequency grid and weights have different lengths");
    }
    auto out = open_output(path);
    for (std::size_t i = 0; i < omegas.size(); ++i) {
        out << std::setprecision(17) << omegas[i] << ' ' << weights[i] << '\n';
    }
    close_output(out, path);
}

void output_self_energy_before_pade(const std::string& path, const MatrixComplex& sigma_c, std::size_t state_0based) {
    if (state_0based >= sigma_c.rows()) {
        throw std::out_of_range("Self-energy output: orbital index out of range");
    }
    auto out = open_output(path);
    for (std::size_t i = 0; i < sigma_c.cols(); ++i) {
        const auto z = sigma_c(state_0based, i);
        out << '(' << std::setprecision(17) << z.real() << ',' << z.imag() << ")\n";
    }
    close_output(out, path);
}

void output_self_energy_after_pade(const std::string& path, const std::vector<Complex>& state, const std::vector<double>& omegas_re,
                                   std::size_t num_pade_params, std::size_t num_points, double fermi_energy,
                                   double x_start, double interval) {
    std::vector<Complex> omegas_im(omegas_re.size());
    for (std::size_t i = 0; i < omegas_re.size(); ++i) {
        omegas_im[i] = Complex{0.0, omegas_re[i]};
    }
    const auto [coeffs, sampled] = get_pade_coefficients_continued_fraction(omegas_im, state, num_pade_params);
    auto out = open_output(path);
    for (std::size_t i = 0; i < num_points; ++i) {
        const double e_iter = x_start + static_cast<double>(i) * interval - fermi_energy;
        const Complex e_c = evaluate_pade_continued_fraction(coeffs, e_iter, sampled);
        out << std::setprecision(17) << (e_iter + fermi_energy) * kHartreeToEv << ' ' << e_c.real() << ' ' << e_c.imag() << '\n';
    }
    close_output(out, path);
}

void output_final_energy_table(const std::vector<double>& mo_energy, const MatrixReal& sigma_x, const MatrixReal& vxc, const std::vector<double>& qp_energy,
                               const std::vector<std::size_t>& states_0based) {
    const auto nmo = mo_energy.size();
    if (sigma_x.rows() != nmo || sigma_x.cols() != nmo || vxc.rows() != nmo ||
        vxc.cols() != nmo || qp_energy.size() != nmo) {
        throw std::invalid_argument("Energy table: inconsistent input dimensions");
    }
    for (const auto state : states_0based) {
        if (state >= nmo) {
            throw std::out_of_range("Energy table: orbital index out of range");
        }
    }
    std::cout << std::left << std::setw(10) << "Orbital" << std::setw(15) << "KS Energy" << std::setw(15) << "Sigma_x"
              << std::setw(15) << "Sigma_c" << std::setw(15) << "Vxc" << std::setw(15) << "QP Energy" << '\n';
    std::cout << std::left << std::setw(10) << "-------" << std::setw(15) << "---------" << std::setw(15) << "-------"
              << std::setw(15) << "-------" << std::setw(15) << "-------" << std::setw(15) << "---------" << '\n';

    for (const auto idx : states_0based) {
        const double sigma_c_qp = qp_energy[idx] + vxc(idx, idx) - mo_energy[idx] - sigma_x(idx, idx);
        std::cout << std::left << std::setw(10) << (idx + 1)
                  << std::setw(15) << mo_energy[idx] * kHartreeToEv
                  << std::setw(15) << sigma_x(idx, idx) * kHartreeToEv
                  << std::setw(15) << sigma_c_qp * kHartreeToEv
                  << std::setw(15) << vxc(idx, idx) * kHartreeToEv
                  << std::setw(15) << qp_energy[idx] * kHartreeToEv << '\n';
    }
}

} // namespace gw
