#pragma once

namespace gw::runtime {

enum class KernelComponent { General, Sigma, HostScreening, PqPanel };

void set_openmp_kernel_loops_enabled(bool enabled) noexcept;
void set_openmp_kernel_loops_enabled(KernelComponent component, bool enabled) noexcept;
bool openmp_kernel_loops_enabled(KernelComponent component = KernelComponent::General) noexcept;

class ScopedKernelPolicy {
public:
    explicit ScopedKernelPolicy(bool enabled) noexcept;
    ~ScopedKernelPolicy();
    ScopedKernelPolicy(const ScopedKernelPolicy&) = delete;
    ScopedKernelPolicy& operator=(const ScopedKernelPolicy&) = delete;

private:
    const ScopedKernelPolicy* previous_;
    bool enabled_;
    friend bool openmp_kernel_loops_enabled(KernelComponent) noexcept;
};

} // namespace gw::runtime
