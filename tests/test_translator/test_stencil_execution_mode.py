"""FragStencilRefEXT also requires StencilRefReplacingEXT on the fragment entry point."""

import re
import shutil
import subprocess

import pytest

import crosstl.translator
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.slang_codegen import SlangCodeGen


def generate(language, body):
    shader = crosstl.translator.parse("shader Probe {" + body + "}")
    return (HLSLCodeGen() if language == "hlsl" else SlangCodeGen()).generate(shader)


STRUCT = "struct Out { uint s @ gl_FragStencilRefEXT; };"
HELPER = STRUCT + """
    Out shade() { Out o; o.s = 2u; return o; }
    fragment { Out main() { return shade(); } }
"""
SOURCES = (
    "fragment { uint main() @ gl_FragStencilRefEXT { return 2u; } }",
    "fragment { void main(out uint s @ SV_StencilRef) { s = 2u; } }",
    "fragment { void main(out int s @ gl_FragStencilRefEXT) { s = 2; } }",
    STRUCT + "fragment { void main(out Out result) { result.s = 2u; } }",
    "fragment { void main(out uint s @ SV_StencilRef0) { s = 2u; } }",
    STRUCT
    + "struct Nested { Out inner; }; fragment { Nested main() { Nested o; o.inner.s = 2u; return o; } }",
    HELPER,
)
MARKER = {
    "hlsl": "vk::ext_execution_mode(5027);",
    "slang": "OpExecutionMode __entryPoint StencilRefReplacingEXT;",
}


@pytest.mark.parametrize("language", MARKER)
@pytest.mark.parametrize("source", SOURCES)
def test_only_the_entry_requests_stencil_replacement(language, source):
    code = generate(language, source)
    assert code.count(MARKER[language]) == 1
    assert code.index("PSMain(" if language == "hlsl" else "main(") < code.index(
        MARKER[language]
    )
    if language == "hlsl":
        assert "#ifdef __spirv__\n    " + MARKER[language] + "\n#endif" in code
    else:
        assert "__target_switch { case spirv: spirv_asm { " + MARKER[
            language
        ] in " ".join(code.split())


@pytest.mark.parametrize("language", MARKER)
@pytest.mark.parametrize(
    "body",
    [
        HELPER.replace(
            "Out main() { return shade(); }",
            "vec4 main() @ gl_FragColor { return vec4(float(shade().s)); }",
        ),
        STRUCT + "fragment { vec4 main() @ gl_FragColor { return vec4(0.0); } }",
        "fragment { float main() @ gl_FragDepth { float SV_StencilRef = 0.5; return SV_StencilRef; } }",
        STRUCT + "vertex { vec4 main() @ gl_Position { return vec4(1.0); } }",
    ],
)
def test_an_unrelated_declaration_or_identifier_does_not_enable_stencil(language, body):
    assert MARKER[language] not in generate(language, body)


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize(
    "language, compiler, entry",
    [("hlsl", "dxc", "PSMain"), ("slang", "slangc", "main")],
)
@pytest.mark.parametrize("source", SOURCES)
def test_the_compiler_emits_the_mode_on_the_actual_entry(
    tmp_path, language, compiler, entry, source
):
    if not shutil.which(compiler) or not shutil.which("spirv-dis"):
        pytest.skip(f"{compiler} and spirv-dis are required")
    shader = tmp_path / f"stencil.{language}"
    shader.write_text(generate(language, source), encoding="utf-8")
    binary = tmp_path / "stencil.spv"
    if language == "hlsl":
        flags = ("dxc", "-T", "ps_6_6", "-E", entry)
        run(*flags, "-spirv", "-fspv-target-env=vulkan1.1", "-Fo", binary, shader)
        dxil = tmp_path / "stencil.dxil"
        run(*flags, "-Fo", dxil, shader)
        assert dxil.read_bytes().startswith(b"DXBC")
    else:
        flags = ("slangc", shader, "-entry", entry, "-stage", "fragment")
        run(*flags, "-target", "spirv", "-profile", "glsl_460", "-o", binary)
        hlsl = tmp_path / "stencil.hlsl"
        run(*flags, "-target", "hlsl", "-profile", "sm_6_6", "-o", hlsl)
        assert "spirv_asm" not in hlsl.read_text(encoding="utf-8")
    if shutil.which("spirv-val"):
        run("spirv-val", "--target-env", "vulkan1.2", binary)
    text = run("spirv-dis", binary)
    fragment = re.search(r"OpEntryPoint Fragment (%\S+)", text)
    assert fragment
    assert "BuiltIn FragStencilRefEXT" in text
    assert text.count(f"OpExecutionMode {fragment[1]} StencilRefReplacingEXT") == 1
