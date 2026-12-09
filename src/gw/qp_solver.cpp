#include "gw/qp_solver.hpp"

#include "gw/pade.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace gw {

std::vector<double> solve_qp_energies(const OrbitalSpace& orbitals,
                                      const MolecularIntegrals& integrals,
                                      const MatrixReal& sigma_x,
                                      const MatrixComplex& sigma_c_im_points,
                                      const std::vector<Complex>& omega_im,
                                      const std::vector<std::size_t>& states,
                                      const GwSettings& settings,
                                      std::vector<double>* residual_out) {
    const auto nmo = orbitals.nmo();
    if (integrals.nmo() != nmo || sigma_x.rows() != nmo || sigma_x.cols() != nmo ||
        sigma_c_im_points.rows() != nmo || sigma_c_im_points.cols() != omega_im.size() ||
        omega_im.size() != settings.num_freq_points_total) {
        throw std::invalid_argument("QP solver: inconsistent input dimensions");
    }
    // Leave an energy unset until its own fixed-point residual is checked.
    // An unrequested orbital has no residual, while a failed solve does.
    const auto missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> qp_energy(nmo, missing);
    std::vector<double> residuals(nmo, missing);
    constexpr std::size_t max_iterations = 200;
    constexpr double tolerance = 1e-6;

    for (const std::size_t state : states) {
        if (state >= nmo) {
            throw std::out_of_range("QP solver: orbital index out of range");
        }
        double current_qp = orbitals.energy(state);
        std::vector<Complex> orbital_sigma(settings.num_freq_points_total);
        for (std::size_t f = 0; f < settings.num_freq_points_total; ++f) {
            orbital_sigma[f] = sigma_c_im_points(state, f);
        }

        const auto [coeffs, sampled] =
            get_pade_coefficients_continued_fraction(omega_im, orbital_sigma, settings.num_pade_params);

        // Evaluate the starting guess and then at most max_iterations
        // updates. The final evaluation checks the last candidate itself.
        for (std::size_t iter = 0; iter <= max_iterations; ++iter) {
            // Pade uses frequencies relative to the Fermi level. The
            // returned QP energy is in the original MO energy reference.
            const double target_omega_qp = current_qp - orbitals.fermi_energy();
            const Complex sigma_c_at_qp = evaluate_pade_continued_fraction(coeffs, target_omega_qp, sampled);
            const double new_qp = orbitals.energy(state)
                                + sigma_c_at_qp.real()
                                + sigma_x(state, state)
                                - integrals.vxc(state, state);
            if (!std::isfinite(new_qp) || !std::isfinite(sigma_c_at_qp.imag())) {
                residuals[state] = std::numeric_limits<double>::infinity();
                break;
            }
            residuals[state] = std::abs(new_qp - current_qp);
            if (residuals[state] < tolerance) {
                qp_energy[state] = current_qp;
                break;
            }
            current_qp = new_qp;
        }
    }
    if (residual_out) {
        *residual_out = std::move(residuals);
    }
    return qp_energy;
}

} // namespace gw
