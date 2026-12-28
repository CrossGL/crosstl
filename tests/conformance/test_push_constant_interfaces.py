"""The host binding of a dual push-constant declaration is target-specific."""

import pytest

from crosstl import translate

from .interface import InterfaceChanged, interface


@pytest.mark.parametrize(
    ("target", "backend", "suffix", "expected"),
    [
        ("glsl", "opengl", "comp", {"kind": "uniform", "slot": 0}),
        ("hlsl", "directx", "hlsl", {"kind": "uniform", "slot": 2, "register": "b2"}),
    ],
)
def test_std430_push_constants_have_a_native_host_binding(
    tmp_path, target, backend, suffix, expected
):
    from .cases import BY_ID

    case = BY_ID["s_push_constant_std430"]
    artifact = tmp_path / f"shader.{suffix}"
    code = translate(str(case.src), backend=backend, format_output=False)
    artifact.write_text(code)
    abi = interface(artifact, target, case.group, True)
    assert abi["bindings"] == (0, 1)
    assert abi["constants"] == expected
    assert "push_constant" in code and artifact.read_text() == code
    with pytest.raises(InterfaceChanged, match="host does not provide"):
        interface(artifact, target, case.group, False)


@pytest.mark.parametrize(
    ("target", "guard", "entry", "push", "native", "extra"),
    [
        (
            "glsl",
            "VULKAN",
            """layout(std430, binding=0) buffer In { int x[]; };
layout(std430, binding=1) buffer Out { int y[]; };
layout(local_size_x=1) in;
void main() {}""",
            "layout(push_constant) uniform P { int v; };",
            "layout(std140, binding=4) uniform P { int v; };",
            "layout(std140, binding=5) uniform Q { int w; };",
        ),
        (
            "hlsl",
            "__spirv__",
            """StructuredBuffer<int> x : register(t0);
RWStructuredBuffer<int> y : register(u1);
[numthreads(1,1,1)] void CSMain() {}""",
            "struct Q { int v; };\n[[vk::push_constant]] ConstantBuffer<Q> P;",
            "cbuffer P : register(b4) { int v; };",
            "cbuffer Q : register(b5) { int w; };",
        ),
    ],
)
def test_guards_cannot_hide_interface_changes(
    tmp_path, target, guard, entry, push, native, extra
):
    path = tmp_path / "shader"

    def binding(code):
        path.write_text(code + "\n" + entry)
        return interface(path, target, 1, True)["constants"]

    conditional = f"#ifdef {guard}\n{push}\n#else\n{native}\n#endif"
    assert binding(conditional)["slot"] == 4
    unbound = native.replace(", binding=4", "").replace(" : register(b4)", "")
    for invalid in (
        conditional.replace(native, ""),
        conditional.replace(native, unbound),
        conditional + "\n" + extra,
        conditional.replace(native, native + "\n" + extra),
        conditional.replace(guard, "OTHER"),
        conditional.replace(push, "int push_constant_value;\n" + extra),
        conditional.replace(push, "#ifdef INNER\n" + push + "\n#endif"),
        conditional.replace("#else", "#elif OTHER"),
        f"#define {guard} 1\n" + conditional,
        '#include "options.h"\n' + conditional,
    ):
        with pytest.raises(InterfaceChanged):
            binding(invalid)
