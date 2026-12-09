#include "runtime/kernel_policy.hpp"

#include <atomic>

namespace gw::runtime {
namespace {

// A run overrides the legacy per-component defaults on its own thread.
// OpenMP workers install the same override explicitly on entry.
thread_local const ScopedKernelPolicy* scoped_policy = nullptr;
#ifdef GW_ENABLE_OPENMP_KERNEL_LOOPS
std::atomic_bool defaults[] = {true, true, true, true};
#endif

} // namespace

void set_openmp_kernel_loops_enabled(bool enabled) noexcept {
#if defined(GW_ENABLE_OPENMP_KERNEL_LOOPS)
    for (auto& value : defaults) {
        value.store(enabled, std::memory_order_relaxed);
    }
#else
    (void)enabled;
#endif
}

void set_openmp_kernel_loops_enabled(KernelComponent component, bool enabled) noexcept {
#ifdef GW_ENABLE_OPENMP_KERNEL_LOOPS
    defaults[static_cast<int>(component)].store(enabled, std::memory_order_relaxed);
#else
    (void)component;
    (void)enabled;
#endif
}

bool openmp_kernel_loops_enabled(KernelComponent component) noexcept {
#if defined(GW_ENABLE_OPENMP_KERNEL_LOOPS)
    return scoped_policy ? scoped_policy->enabled_
                         : defaults[static_cast<int>(component)].load(std::memory_order_relaxed);
#else
    (void)component;
    return false;
#endif
}

ScopedKernelPolicy::ScopedKernelPolicy(bool enabled) noexcept
    : previous_(scoped_policy), enabled_(enabled) {
    scoped_policy = this;
}

ScopedKernelPolicy::~ScopedKernelPolicy() {
    scoped_policy = previous_;
}

} // namespace gw::runtime
