// The part of the CUDA driver and of the HIP runtime that CrossTL calls, for kernels compiled for the CPU.
// A module image is the path of a shared library. A launch runs the threads of the grid one after the other.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <link.h>

namespace {
typedef void (*Kernel)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef void (*Place)(const unsigned*, const unsigned*, const unsigned*, const unsigned*);
struct Function {
    Kernel kernel;
    Place place;
    const int* parameters;
};
Function function;

int load(void** module, const void* image) {
    *module = dlopen(static_cast<const char*>(image), RTLD_NOW | RTLD_LOCAL);
    return *module ? 0 : 200;
}
int unload(void* module) { return dlclose(module); }
int find(void** result, void* module, const char* name) {
    function.kernel = reinterpret_cast<Kernel>(dlsym(module, name));
    function.place = reinterpret_cast<Place>(dlsym(module, "crosstl_place_thread"));
    function.parameters = static_cast<const int*>(dlsym(module, "crosstl_parameters"));
    *result = &function;
    return function.kernel && function.place && function.parameters ? 0 : 500;
}
int global(uint64_t* address, size_t* size, void* module, const char* name) {
    void* found = dlsym(module, name);
    if (!found) return 500;
    Dl_info info;
    const ElfW(Sym)* symbol = nullptr;
    dladdr1(found, &info, (void**)&symbol, RTLD_DL_SYMENT);
    *address = reinterpret_cast<uint64_t>(found);
    *size = symbol ? symbol->st_size : 0;
    return 0;
}
int allocate(uint64_t* address, size_t size) {
    *address = reinterpret_cast<uint64_t>(malloc(size));
    return *address ? 0 : 2;
}
int release(uint64_t address) {
    free(reinterpret_cast<void*>(address));
    return 0;
}
int write(uint64_t address, const void* data, size_t size) {
    memcpy(reinterpret_cast<void*>(address), data, size);
    return 0;
}
int read(void* data, uint64_t address, size_t size) {
    memcpy(data, reinterpret_cast<const void*>(address), size);
    return 0;
}
int launch(void* handle, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** parameters) {
    Function* found = static_cast<Function*>(handle);
    uint64_t values[6] = {};
    for (int i = 0; i < *found->parameters; ++i) memcpy(&values[i], parameters[i], 8);
    unsigned grid[3] = {gx, gy, gz}, size[3] = {bx, by, bz};
    for (unsigned group = 0; group < gx * gy * gz; ++group) {
        for (unsigned thread = 0; thread < bx * by * bz; ++thread) {
            unsigned block[3] = {group % gx, group / gx % gy, group / gx / gy};
            unsigned local[3] = {thread % bx, thread / bx % by, thread / bx / by};
            found->place(grid, size, block, local);
            found->kernel(values[0], values[1], values[2], values[3], values[4], values[5]);
        }
    }
    return 0;
}
int devices() { return getenv("CROSSTL_TEST_NO_DEVICE") ? 0 : 1; }
}  // namespace

#define DRIVER(prefix, count, sized, launcher, synchronize)                                                        \
    extern "C" int prefix##Init(unsigned) { return 0; }                                                            \
    extern "C" int count(int* result) { *result = devices(); return 0; }                                           \
    extern "C" int prefix##DeviceGet(int* device, int ordinal) { *device = ordinal; return 0; }                    \
    extern "C" int prefix##DeviceGetName(char* name, int size, int) { strncpy(name, "CPU", size); return 0; }      \
    extern "C" int prefix##ModuleLoadData(void** m, const void* image) { return load(m, image); }                  \
    extern "C" int prefix##ModuleUnload(void* m) { return unload(m); }                                             \
    extern "C" int prefix##ModuleGetFunction(void** f, void* m, const char* n) { return find(f, m, n); }           \
    extern "C" int prefix##ModuleGetGlobal##sized(uint64_t* a, size_t* s, void* m, const char* n) { return global(a, s, m, n); } \
    extern "C" int prefix##MemcpyHtoD##sized(uint64_t a, const void* d, size_t s) { return write(a, d, s); }       \
    extern "C" int prefix##MemcpyDtoH##sized(void* d, uint64_t a, size_t s) { return read(d, a, s); }              \
    extern "C" int launcher(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, \
                            unsigned, void*, void** p, void**) { return launch(f, gx, gy, gz, bx, by, bz, p); }    \
    extern "C" int synchronize() { return 0; }

DRIVER(cu, cuDeviceGetCount, _v2, cuLaunchKernel, cuCtxSynchronize)
extern "C" int cuMemAlloc_v2(uint64_t* a, size_t s) { return allocate(a, s); }
extern "C" int cuMemFree_v2(uint64_t a) { return release(a); }
extern "C" int cuCtxCreate_v2(void** context, unsigned, int) { *context = &function; return 0; }
extern "C" int cuCtxDestroy_v2(void*) { return 0; }
extern "C" int cuGetErrorName(int, const char** name) { *name = "CUDA_ERROR_NOT_FOUND"; return 0; }

DRIVER(hip, hipGetDeviceCount, , hipModuleLaunchKernel, hipDeviceSynchronize)
extern "C" int hipMalloc(uint64_t* a, size_t s) { return allocate(a, s); }
extern "C" int hipFree(uint64_t a) { return release(a); }
extern "C" int hipSetDevice(int) { return 0; }
extern "C" const char* hipGetErrorName(int) { return "hipErrorNotFound"; }
