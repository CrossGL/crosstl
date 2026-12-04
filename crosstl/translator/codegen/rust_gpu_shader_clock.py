"""The GLSL shader clock built-ins on rust-gpu: ``spirv_std::arch::read_clock_khr`` and ``read_clock_uvec2_khr``.

``clockARB`` and ``clockRealtimeEXT`` (``GL_ARB_shader_clock``, ``GL_EXT_shader_realtime_clock``) return the counter
as a ``uint64_t``, ``clock2x32ARB`` and ``clockRealtime2x32EXT`` as a ``uvec2`` with the low word first. spirv-std
(``arch.rs``) reads it with ``OpReadClockKHR`` at the scope its constant generic parameter names: ``read_clock_khr``
returns the ``u64`` and ``read_clock_uvec2_khr`` the ``UVec2`` in the same word order. As glslang does, the ``ARB``
forms read at ``Subgroup`` scope and the ``Realtime`` forms at ``Device`` scope. The crate enables the
``ShaderClockKHR`` capability and the ``SPV_KHR_shader_clock`` extension as target features.
"""

from __future__ import annotations

__all__ = ["RUST_SHADER_CLOCKS", "generate_rust_shader_clock_call"]

# CrossGL name -> (memory scope, spirv-std function).
RUST_SHADER_CLOCKS = {
    "clockARB": ("Subgroup", "read_clock_khr"),
    "clock2x32ARB": ("Subgroup", "read_clock_uvec2_khr"),
    "clockRealtimeEXT": ("Device", "read_clock_khr"),
    "clockRealtime2x32EXT": ("Device", "read_clock_uvec2_khr"),
}


def generate_rust_shader_clock_call(generator, func_name, arguments) -> str:
    """The spirv-std call that reads the shader clock ``func_name`` names; a call with operands is refused."""
    scope, function = RUST_SHADER_CLOCKS[func_name]
    arguments = list(arguments or [])
    if arguments:
        return generator.refuse_lowering(
            f"shader clock builtin: '{func_name}' takes no operands; got {len(arguments)}",
            "0",
        )
    return f"spirv_std::arch::{function}::<{{ spirv_std::memory::Scope::{scope} as u32 }}>()"
