"""Preprocessor support for CUDA source imports."""

from typing import Dict, List, Optional

from crosstl.backend.CUDA.assertions import (
    disable_assertions,
    include_assertions,
)
from crosstl.backend.DirectX.macro_expansion import CPP_MACROS
from crosstl.backend.DirectX.preprocessor import HLSLPreprocessor
from crosstl.backend.toolkit_headers import CUDA_HEADERS

PRESERVED_INCLUDE_SENTINEL = "__CROSSGL_CUDA_PRESERVED_INCLUDE__ "


class CudaPreprocessor(HLSLPreprocessor):
    """Small CUDA preprocessor used before lexing imported source files.

    An imported source is read as NVCC's device compilation pass reads it (NVCC manual, "Supported Phases" and
    the predefined macros ``__NVCC__``, ``__CUDACC__``, ``__CUDA_ARCH__`` and ``__CUDACC_VER_*__``): the
    compiler macros are defined with the values NVCC 13.0 gives them for ``-arch=sm_80``, the architecture the
    CUDA validators compile for, and ``CUDART_VERSION`` with the value of the ``cuda_runtime.h`` NVCC includes
    implicitly. So ``#ifdef __CUDA_ARCH__`` selects the device code and ``#if __CUDA_ARCH__ >= N`` the code a
    compute capability 8.0 device compiles. A caller's ``defines`` override any of them.
    """

    macro_dialect = CPP_MACROS
    toolkit_headers = CUDA_HEADERS
    has_include_next = True
    sibling_keeps_include_position = False

    DEVICE_PASS_DEFINES = {
        "__NVCC__": "1",
        "__CUDACC__": "1",
        "__CUDA_ARCH__": "800",
        "__CUDACC_VER_MAJOR__": "13",
        "__CUDACC_VER_MINOR__": "0",
        "__CUDACC_VER_BUILD__": "88",
        "CUDART_VERSION": "13000",
    }

    DEFAULT_PLATFORM_DEFINES = {
        "__linux__": "1",
        "__unix__": "1",
    }
    PLATFORM_DEFINE_NAMES = {
        "__APPLE__",
        "__MACH__",
        "__linux__",
        "__unix__",
        "_WIN32",
        "_WIN64",
        "WIN32",
        "WIN64",
        "linux",
    }

    def __init__(
        self,
        include_paths: Optional[List[str]] = None,
        defines: Optional[Dict[str, str]] = None,
        strict: bool = False,
        max_expansion_depth: int = 64,
    ):
        merged_defines = defines
        if not strict:
            merged_defines = dict(self.DEFAULT_PLATFORM_DEFINES)
            if defines:
                if any(name in defines for name in self.PLATFORM_DEFINE_NAMES):
                    merged_defines = {}
            merged_defines.update(self.DEVICE_PASS_DEFINES)
            merged_defines.update(defines or {})

        super().__init__(
            include_paths=include_paths,
            defines=merged_defines,
            strict=strict,
            max_expansion_depth=max_expansion_depth,
        )
        disable_assertions(self.macros)

    def preprocess(self, code: str, file_path: Optional[str] = None) -> str:
        processed = super().preprocess(code, file_path=file_path)
        return processed.replace(PRESERVED_INCLUDE_SENTINEL, "#include ")

    def _handle_include(
        self, rest: str, file_path: Optional[str], after_current: bool = False
    ):
        include_assertions(self.macros, rest)
        included = super()._handle_include(rest, file_path, after_current)
        if included is not None or self.strict:
            return included
        include_target = rest.strip()
        if include_target.startswith("<") and include_target.endswith(">"):
            return f"{PRESERVED_INCLUDE_SENTINEL}{include_target}"
        return None
