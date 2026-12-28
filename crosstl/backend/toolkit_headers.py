"""Headers that a source language's own toolkit supplies.

``#include "cuda_runtime.h"`` names no file of the program. A quoted header that no include directory holds is
looked for again as ``#include <cuda_runtime.h>`` ([cpp.include]/3), and the compiler finds it there. These patterns
tell such a header from one that is really missing. Each matches a whole header name.
"""

import re

_C_HEADERS = (
    "assert|ctype|errno|float|inttypes|limits|math|stdarg|stdbool|stddef|stdint|stdio"
    "|stdlib|string|time"
)
_CPP_HEADERS = (
    "algorithm|array|atomic|bit|chrono|cmath|complex|cassert|cfloat|climits|cstdarg|cstddef|cstdint"
    "|cstdio|cstdlib|cstring|functional|iomanip|iostream|iterator|limits|map|memory|numeric|random"
    "|sstream|stdexcept|string|tuple|type_traits|utility|vector"
)
_STANDARD = rf"(?:{_C_HEADERS})\.h|{_CPP_HEADERS}"

CUDA_HEADERS = re.compile(
    rf"{_STANDARD}"
    r"|cuda(?:_runtime|_runtime_api|_bf16|_fp16|_fp8|_tile|_gl_interop|GL)?\.h"
    r"|cu(?:Complex|blas|blas_v2|fft|fftXt|rand|rand_kernel|sparse|solverDn)\.h"
    r"|(?:builtin|device|driver|surface|texture|vector)_types\.h"
    r"|(?:device|math|surface|texture_fetch|vector)_functions\.h"
    r"|(?:channel_descriptor|device_launch_parameters|host_config|host_defines|math_constants)\.h"
    r"|(?:crt|cub|cuda/std|nvtx3|thrust)/.+"
)
HIP_HEADERS = re.compile(
    rf"{_STANDARD}"
    r"|hip/(?:hip_\w+|\w+_types|\w+_functions|channel_descriptor|device_library_decls)\.h"
    r"|(?:hip/amd_detail|hip/nvidia_detail|hipcub|rocprim|rocrand|thrust)/.+"
)
HLSL_HEADERS = re.compile(r"(?:dx|vk)/.+")
METAL_HEADERS = re.compile(
    rf"{_STANDARD}|metal_\w+|TargetConditionals\.h"
    r"|(?:CoreImage|MetalPerformancePrimitives|RealityKit|SceneKit|metal|simd)/.+"
)
OPENCL_HEADERS = re.compile(r"opencl-c(?:-base)?\.h|CL/.+")
