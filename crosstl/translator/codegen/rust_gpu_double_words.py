"""The words of a ``double`` in Rust output.

GLSL's ``packDouble2x32`` makes a ``double`` of two 32-bit words, the first being the least significant, and
``unpackDouble2x32`` takes one apart (GLSL 4.60 section 8.4 "Floating-Point Pack and Unpack Functions"). Rust's
``f64::from_bits`` and ``to_bits`` go through ``u64``, which needs the ``Int64`` capability a device can lack beside
``Float64``. SPIR-V's ``OpBitcast`` converts between ``f64`` and ``UVec2`` itself, in the same word order, so the two
calls become functions that hold one, which :func:`add_double_word_functions` writes where the program calls them.
"""

from __future__ import annotations

__all__ = ["DOUBLE_WORDS", "add_double_word_functions"]

# CrossGL name -> (Rust function, Rust scalar and vector size or 0 of the operand).
DOUBLE_WORDS = {
    "packDouble2x32": ("__cgl_pack_double_2x32", ("u32", 2)),
    "unpackDouble2x32": ("__cgl_unpack_double_2x32", ("f64", 0)),
}
_ANCHOR = "use spirv_std::spirv;\n"
_TYPES = {
    "__cgl_pack_double_2x32": ("UVec2", "f64", "0.0f64"),
    "__cgl_unpack_double_2x32": ("f64", "UVec2", "UVec2::ZERO"),
}


def _function(name):
    source, result, zero = _TYPES[name]
    return f"""
#[inline(always)]
fn {name}(source: {source}) -> {result} {{
    let mut result = {zero};
    unsafe {{
        asm!(
            "%source = OpLoad _ {{source}}",
            "%result = OpBitcast typeof*{{result}} %source",
            "OpStore {{result}} %result",
            source = in(reg) &source,
            result = in(reg) &mut result,
        );
    }}
    result
}}
"""


def add_double_word_functions(code):
    """``code`` with the functions of :data:`DOUBLE_WORDS` it calls, after its imports."""
    functions = "".join(_function(name) for name in _TYPES if f"{name}(" in code)
    return code.replace(_ANCHOR, _ANCHOR + functions, 1) if functions else code
