// Physical-device accounting for an explicit whole-GPU budget. The optional
// NVML driver library is resolved at runtime; a requested budget never silently
// falls back to CUDA's process-local view of memory under Windows/WDDM.
#pragma once
#include <cstddef>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include "strata/platform/memory.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::poly {
struct PhysicalVram {
    size_t used, total;
    // WDDM grants a process a residency budget, distinct from the card's size.
    // It must be queried in this process; a monitor process has different usage.
    size_t process_used = 0, process_budget = 0;
    bool process_budget_valid = false;
};
#ifdef _WIN32
// WDDM residency budget of this process on the CUDA device's adapter, through
// upstream's DXGI query (strata::platform::gpu_local_memory_budget).
inline void process_vram_budget(int device, PhysicalVram& memory) {
    static bool warned = false;
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess || properties.tccDriver ||
        !properties.luidDeviceNodeMask) {
        if (!warned) std::fprintf(stderr, "strata-poly: CUDA device %d WDDM residency budget unavailable (CUDA adapter LUID); "
                                          "retaining physical-device VRAM accounting\n", device);
        warned = true;
        return;
    }
    uint64_t budget = 0, usage = 0;
    std::string why;
    if (!strata::platform::gpu_local_memory_budget(properties.luid, budget, usage, why)) {
        if (!warned) std::fprintf(stderr, "strata-poly: CUDA device %d WDDM residency budget unavailable (%s); "
                                          "retaining physical-device VRAM accounting\n", device, why.c_str());
        warned = true;
        return;
    }
    memory.process_used = size_t(usage);
    memory.process_budget = size_t(budget);
    memory.process_budget_valid = true;
}
#endif
inline PhysicalVram physical_vram(int device) {
    using Handle = void*;
    struct Memory { unsigned long long total, free, used; };
    struct Nvml {
#ifdef _WIN32
        HMODULE library = LoadLibraryW(L"nvml.dll");
        void* sym(const char* s) { return library ? reinterpret_cast<void*>(GetProcAddress(library, s)) : nullptr; }
#else
        void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        void* sym(const char* s) { return library ? dlsym(library, s) : nullptr; }
#endif
        using Init = int(*)();
        using Device = int(*)(const char*, Handle*);
        using Info = int(*)(Handle, Memory*);
        Device get_device = reinterpret_cast<Device>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
        Info get_info = reinterpret_cast<Info>(sym("nvmlDeviceGetMemoryInfo"));
        Nvml() {
            const auto init = reinterpret_cast<Init>(sym("nvmlInit_v2"));
            if (!init || !get_device || !get_info || init() != 0)
                throw std::runtime_error("--vram-total-limit-mib requires working NVIDIA NVML physical-device accounting");
        }
    };
    static Nvml nvml;
    char pci[32] = {};
    if (cudaDeviceGetPCIBusId(pci, sizeof(pci), device) != cudaSuccess)
        throw std::runtime_error("cannot resolve the CUDA device's PCI identity for its total VRAM budget");
    Handle handle = nullptr;
    Memory memory = {};
    if (nvml.get_device(pci, &handle) != 0 || nvml.get_info(handle, &memory) != 0 || !memory.total)
        throw std::runtime_error("NVML cannot read physical GPU usage; refusing to ignore the total VRAM budget");
    PhysicalVram result{size_t(memory.used), size_t(memory.total)};
#ifdef _WIN32
    process_vram_budget(device, result);
#endif
    return result;
}
inline size_t budget_headroom(size_t cap, size_t used, size_t reserve) {
    return used < cap && cap - used > reserve ? cap - used - reserve : 0;
}
inline size_t budget_headroom(size_t cap, const PhysicalVram& memory, size_t reserve) {
    const size_t physical = budget_headroom(cap, memory.used, reserve);
    return memory.process_budget_valid
        ? std::min(physical, budget_headroom(memory.process_budget, memory.process_used, reserve))
        : physical;
}
inline bool budget_exceeded(size_t cap, const PhysicalVram& memory) {
    return memory.used > cap ||
        (memory.process_budget_valid && memory.process_used > memory.process_budget);
}
inline size_t budget_reclaim(size_t cap, const PhysicalVram& memory, size_t reserve) {
    const size_t target = cap > reserve ? cap - reserve : 0;
    size_t reclaim = memory.used > cap ? memory.used - target : 0;
    if (memory.process_budget_valid && memory.process_used > memory.process_budget) {
        const size_t process_target = memory.process_budget > reserve ? memory.process_budget - reserve : 0;
        reclaim = std::max(reclaim, memory.process_used - process_target);
    }
    return reclaim;
}
}
