"""Execution barriers, the image fence and same-buffer atomic operands in the rust-gpu output.

spirv-std names no function for a control barrier without memory semantics or for a device-scope fence over image
memory, so CrossGL's ``workgroupExecutionBarrier`` and ``subgroupExecutionBarrier`` are its ``control_barrier`` with
workgroup or subgroup scopes and no semantics, and ``memoryBarrierImage`` is its ``memory_barrier`` at device scope
with acquire-release semantics over image memory: the operands the SPIR-V output gives the same barriers.

An atomic borrows its location with ``&mut`` for the whole call, so an operand that reads the same buffer,
``atomicAdd(data[0], data[1])``, is evaluated into a binding before the borrow (rustc E0503 otherwise). Each crate
compiles with rust-gpu for Vulkan 1.1 when rust-gpu is available.
"""

from __future__ import annotations

import re

import pytest

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)

_NONE = "{ spirv_std::memory::Semantics::NONE.bits() }"


def _rust(code: str) -> str:
    return generate_code(parse_code(tokenize_code(code)))


def _kernel(body: str) -> str:
    return f"""
shader S {{
    buffer uint* data;
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        shared uint counter;
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            {body}
        }}
    }}
}}
"""


@pytest.mark.parametrize(
    "barrier, spelling",
    [
        (
            "workgroupExecutionBarrier",
            "spirv_std::arch::control_barrier::<{ spirv_std::memory::Scope::Workgroup as u32 }, "
            f"{{ spirv_std::memory::Scope::Workgroup as u32 }}, {_NONE}>();",
        ),
        (
            "subgroupExecutionBarrier",
            "spirv_std::arch::control_barrier::<{ spirv_std::memory::Scope::Subgroup as u32 }, "
            f"{{ spirv_std::memory::Scope::Subgroup as u32 }}, {_NONE}>();",
        ),
        (
            "memoryBarrierImage",
            "spirv_std::arch::memory_barrier::<{ spirv_std::memory::Scope::Device as u32 }, "
            "{ spirv_std::memory::Semantics::ACQUIRE_RELEASE.bits() "
            "| spirv_std::memory::Semantics::IMAGE_MEMORY.bits() }>();",
        ),
    ],
)
def test_barriers_are_spirv_std_control_and_memory_barriers(
    barrier, spelling, tmp_path
):
    code = _rust(
        _kernel(
            f"data[i] = 1u;\n            {barrier}();\n            data[i] = data[i] + 1u;"
        )
    )
    assert spelling in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_atomic_operands_reading_the_location_buffer_are_bound_first(tmp_path):
    code = _rust(
        _kernel(
            "uint old = atomicCompSwap(data[2], data[3], data[4] + 1u);\n"
            "            atomicAdd(counter, counter);\n"
            "            data[i] = atomicAdd(data[0], -data[1]) + atomicExchange(data[5], old);"
        )
    )
    compact = re.sub(r"\s+", " ", code)
    # atomicCompSwap's value is stored before its comparator, so the bindings follow spirv_std's operand order.
    assert (
        "let __cgl_atomic_value_0 = (data[4] + 1); let __cgl_atomic_value_1 = data[3];"
        in compact
    ), code
    assert "(&mut data[2], __cgl_atomic_value_0, __cgl_atomic_value_1)" in compact, code
    assert "let __cgl_atomic_value_0 = (*counter);" in compact, code
    assert "let __cgl_atomic_value_0 = (data[1]).wrapping_neg();" in compact, code
    # An operand that reads another variable is passed as it is.
    assert "(&mut data[5], old)" in compact, code
    assert_generated_rust_smoke_compiles(code, tmp_path)
