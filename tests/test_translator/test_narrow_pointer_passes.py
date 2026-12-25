"""HLSL output renders a module a fixed number of times, however many helpers write through narrow pointers."""

import pytest

import crosstl
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from tools.coverage import validators

KERNEL = """
__device__ void bump{0}(__nv_fp8_e4m3 *out, unsigned k) {{ out[k].__x = (unsigned char)(out[k].__x + {0}); }}
extern "C" __global__ void k{0}(__nv_fp8_e4m3 *out) {{ bump{0}(out, threadIdx.x); }}
"""


@pytest.mark.parametrize("count", [1, 5])
def test_layouts_of_all_helpers_are_found_together(tmp_path, monkeypatch, count):
    passes = []
    render = HLSLCodeGen._generate_program_attempt

    def counted(self, *args, **kwargs):
        passes.append(1)
        return render(self, *args, **kwargs)

    monkeypatch.setattr(HLSLCodeGen, "_generate_program_attempt", counted)
    path = tmp_path / "module.cu"
    path.write_text(
        '#include "cuda_fp8.h"\n' + "".join(map(KERNEL.format, range(count))),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert len(passes) <= 3
    if not validators.missing("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log
