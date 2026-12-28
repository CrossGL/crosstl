"""Uniform-shaped probes: a fragment-stage probe that reads its arguments from uniform arrays and keeps its result in
a local array, as every WebGL probe does (:class:`.languages.WebGL`).

A probe of a function or a method (:func:`.probes.build`) reads its arguments from storage buffers and writes its
result to one. GLSL ES 3.00, the language of WebGL 2, has no storage buffers, so a translation matrix cell into WebGL
(:mod:`.pairs`) translates its source language's probe in this shape instead, and the translation is refused or
accepted for the feature rather than for the buffers. Each dialect here is its language's, with each input buffer
declared as a uniform array of :data:`.dialect.UNIFORM_ARRAY_LENGTH` elements, at the binding the buffer had: in a
uniform block in GLSL and GLSL ES, in a constant buffer in HLSL and Slang, in a struct in Metal's constant address
space, and in Rust and WGSL as arrays of 4-vectors for a 16-byte uniform stride. The output buffer becomes a
local array of one element.
"""

from __future__ import annotations

from .dialect import UNIFORM_ARRAY_LENGTH, Buffer, Dialect, ProbeError, uniform_read
from .hlsl import HLSL, Slang
from .languages import GLES, GLSL, WGSL, Metal
from .rust import Rust

# The probe's stage: the only one GLSL ES 3.00 shares with the stages of the functions the probes call.
STAGE = "fragment"


class _Shape:
    """The frame of every uniform-shaped dialect: a fragment shader whose last buffer, its output, is a local array."""

    def read(self, buffer: str, offset: int) -> str:
        return uniform_read(buffer, offset)

    def local(self, kind: str, name: str) -> str:
        return f"{kind} {name}[1];"

    def fragment(self, buffers: list[Buffer], body: list[str], **parts) -> str:
        *inputs, (kind, name) = buffers
        return super().fragment(inputs, [self.local(kind, name), *body], **parts)


class _Blocks(_Shape):
    def _globals(self, buffers: list[Buffer], parts: dict) -> list[str]:
        lines = [
            f"layout(std140, binding = {binding}) uniform B{binding} "
            f"{{ {kind} {name}[{UNIFORM_ARRAY_LENGTH}]; }};"
            for binding, (kind, name) in enumerate(buffers)
        ]
        return lines + list(parts.get("declarations", ()))


class UniformGLSL(_Blocks, GLSL):
    pass


class UniformGLES(_Blocks, GLES):
    pass


class _ConstantBuffers(_Shape):
    def _globals(self, buffers: list[Buffer], parts: dict) -> list[str]:
        lines = list(parts.get("prelude", ()))
        lines += [
            f"cbuffer B{binding} : register(b{binding}) "
            f"{{ {kind} {name}[{UNIFORM_ARRAY_LENGTH}]; }};"
            for binding, (kind, name) in enumerate(buffers)
        ]
        return lines + list(parts.get("declarations", ()))


class UniformHLSL(_ConstantBuffers, HLSL):
    pass


class UniformSlang(_ConstantBuffers, Slang):
    pass


class UniformMetal(_Shape, Metal):
    """Metal's buffer arguments are pointers or references, so each array is the member of a struct the fragment
    function takes by reference in the constant address space."""

    def read(self, buffer: str, offset: int) -> str:
        return f"u_{buffer}.{uniform_read(buffer, offset)}"

    def _params(self, buffers: list[Buffer], parts: dict) -> list[str]:
        return [
            f"constant U_{name}& u_{name} [[buffer({binding})]]"
            for binding, (_, name) in enumerate(buffers)
        ]

    def fragment(self, buffers: list[Buffer], body: list[str], **parts) -> str:
        structs = [
            f"struct U_{name} {{ {kind} {name}[{UNIFORM_ARRAY_LENGTH}]; }};"
            for kind, name in buffers[:-1]
        ]
        declarations = [*structs, *parts.pop("declarations", ())]
        return super().fragment(buffers, body, declarations=declarations, **parts)


class UniformRust(Rust):
    """The derivative and sampled-image probes keep the result in the fragment color."""

    def read(self, buffer: str, offset: int) -> str:
        uniform_read(buffer, offset)
        vector, lane = divmod(offset, 4)
        return f"{buffer}[{vector}].{'xyzw'[lane]}"

    def fragment(self, buffers: list[Buffer], body: list[str], **parts) -> str:
        *inputs, (kind, output) = buffers
        if any(t != "f32" for t, _ in inputs) or kind not in ("f32", "Vec4"):
            raise ProbeError(
                "Rust uniform probes need float inputs and a float or Vec4 result"
            )
        params = [
            f"#[spirv(uniform, descriptor_set = 0, binding = {binding})] {name}: &[Vec4; {UNIFORM_ARRAY_LENGTH // 4}]"
            for binding, (_, name) in enumerate(inputs)
        ]
        zero = "0.0" if kind == "f32" else "Vec4::ZERO"
        local = f"let mut {output}: [{kind}; 1] = [{zero}; 1];"
        value = f"{output}[i]"
        color = f"Vec4::splat({value})" if kind == "f32" else value
        parts = {**parts, "params": [*parts.get("params", ()), "color: &mut Vec4"]}
        return self._entry(
            ("#[spirv(fragment)]", *params),
            [],
            ["let i = 0usize;", local, *body, f"*color = {color};"],
            parts,
        )


class UniformWGSL(_Shape, WGSL):
    _LANES = 4

    def read(self, buffer: str, offset: int) -> str:
        uniform_read(buffer, offset)
        index = f"(i + {offset}u)"
        return f"{buffer}[{index} / {self._LANES}u][{index} % {self._LANES}u]"

    def local(self, kind: str, name: str) -> str:
        return f"var {name}: array<{kind}, 1>;"

    def _globals(self, buffers: list[Buffer], parts: dict) -> list[str]:
        lines = list(parts.get("prelude", ()))
        lines += [
            f"@group(0) @binding({binding}) var<uniform> {name}: "
            f"array<vec{self._LANES}<{kind}>, {UNIFORM_ARRAY_LENGTH // self._LANES}>;"
            for binding, (kind, name) in enumerate(buffers)
        ]
        return lines + list(parts.get("declarations", ()))


DIALECTS: dict[str, Dialect] = {
    d.language: d
    for d in (
        UniformGLES(),
        UniformGLSL(),
        UniformHLSL(),
        UniformMetal(),
        UniformRust(),
        UniformSlang(),
        UniformWGSL(),
    )
}
