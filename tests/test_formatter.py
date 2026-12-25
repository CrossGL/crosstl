import json
import shutil
from unittest import mock

import pytest

import crosstl
from crosstl.formatter import (
    CodeFormatter,
    ShaderLanguage,
    format_file,
    format_shader_code,
)


class TestShaderLanguage:
    def test_enum_values(self):
        assert ShaderLanguage.HLSL.value == "hlsl"
        assert ShaderLanguage.GLSL.value == "glsl"
        assert ShaderLanguage.METAL.value == "metal"
        assert ShaderLanguage.SPIRV.value == "spirv"
        assert ShaderLanguage.MOJO.value == "mojo"
        assert ShaderLanguage.WGSL.value == "wgsl"
        assert ShaderLanguage.UNKNOWN.value == "unknown"


class TestCodeFormatter:
    def test_init_with_no_tools(self):
        with mock.patch("shutil.which", return_value=None):
            formatter = CodeFormatter()
            assert formatter.has_clang is False
            assert formatter.has_spirv_tools is False

    def test_init_with_tools(self):
        with mock.patch("shutil.which", return_value="/usr/bin/fake-tool"):
            formatter = CodeFormatter()
            assert formatter.has_clang is True
            assert formatter.has_spirv_tools is True

    def test_detect_language(self):
        formatter = CodeFormatter()

        assert formatter.detect_language("shader.hlsl") == ShaderLanguage.HLSL
        assert formatter.detect_language("shader.hlsli") == ShaderLanguage.HLSL
        assert formatter.detect_language("shader.fx") == ShaderLanguage.HLSL
        assert formatter.detect_language("shader.fxh") == ShaderLanguage.HLSL
        assert formatter.detect_language("shader.glsl") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.vert") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.vsh") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.vertex") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.frag") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.fsh") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.fragment") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.cs") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.csh") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.compute") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.gs") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.gsh") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.geometry") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.tcs") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.tes") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.mesh") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.task") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rgen") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rint") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rahit") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rchit") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rmiss") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.rcall") == ShaderLanguage.GLSL
        assert formatter.detect_language("shader.metal") == ShaderLanguage.METAL
        assert formatter.detect_language("shader.msl") == ShaderLanguage.METAL
        assert formatter.detect_language("shader.spvasm") == ShaderLanguage.SPIRV
        assert formatter.detect_language("shader.vulkan") == ShaderLanguage.SPIRV
        assert formatter.detect_language("shader.slangh") == ShaderLanguage.SLANG
        assert formatter.detect_language("shader.wgsl") == ShaderLanguage.WGSL
        assert formatter.detect_language("shader.mojo") == ShaderLanguage.MOJO
        assert formatter.detect_language("shader.cuh") == ShaderLanguage.CUDA
        assert formatter.detect_language("shader.cuda") == ShaderLanguage.CUDA
        assert formatter.detect_language("shader.rust") == ShaderLanguage.RUST
        assert formatter.detect_language("shader.txt") == ShaderLanguage.UNKNOWN

    def test_format_code_language_detection(self):
        formatter = CodeFormatter()

        formatter._format_with_clang = mock.MagicMock(return_value="clang_formatted")
        formatter._format_spirv = mock.MagicMock(return_value="spirv_formatted")

        assert (
            formatter.format_code("code", file_path="shader.hlsl") == "clang_formatted"
        )
        assert (
            formatter.format_code("code", file_path="shader.glsl") == "clang_formatted"
        )
        assert (
            formatter.format_code("code", file_path="shader.metal") == "clang_formatted"
        )
        assert (
            formatter.format_code("code", file_path="shader.spvasm")
            == "spirv_formatted"
        )

        assert (
            formatter.format_code("code", language=ShaderLanguage.HLSL)
            == "clang_formatted"
        )
        assert (
            formatter.format_code("code", language=ShaderLanguage.SPIRV)
            == "spirv_formatted"
        )

        assert formatter.format_code("code", language="hlsl") == "clang_formatted"
        assert formatter.format_code("code", language="spirv") == "spirv_formatted"

    def test_mojo_and_wgsl_formatting_are_quiet_passthrough(self):
        formatter = CodeFormatter()

        with mock.patch("crosstl.formatter.logger.warning") as mock_warning:
            assert formatter.format_code("code", language=ShaderLanguage.MOJO) == "code"
            assert formatter.format_code("code", file_path="shader.mojo") == "code"
            assert formatter.format_code("code", language=ShaderLanguage.WGSL) == "code"
            assert formatter.format_code("code", file_path="shader.wgsl") == "code"

        mock_warning.assert_not_called()

    def test_format_with_clang(self):
        formatter = CodeFormatter()
        formatter.has_clang = False

        assert formatter._format_with_clang("code", ShaderLanguage.HLSL) == "code"

        formatter.has_clang = True
        formatter.clang_format_path = "clang-format"

        with mock.patch("tempfile.NamedTemporaryFile") as mock_tempfile, mock.patch(
            "subprocess.run"
        ) as mock_run, mock.patch(
            "builtins.open", mock.mock_open(read_data="formatted_code")
        ), mock.patch(
            "os.unlink"
        ):

            mock_tempfile.return_value.__enter__.return_value.name = "temp.hlsl"
            mock_run.return_value.returncode = 0

            result = formatter._format_with_clang("code", ShaderLanguage.HLSL)
            assert result == "formatted_code"

            mock_run.return_value.returncode = 1
            result = formatter._format_with_clang("code", ShaderLanguage.HLSL)
            assert result == "code"

    def test_format_spirv(self):
        formatter = CodeFormatter()
        formatter.has_spirv_tools = False

        assert formatter._format_spirv("code") == "code"

        formatter._make_spirv_readable = mock.MagicMock(return_value="readable_code")

        formatter.has_spirv_tools = True
        formatter.spirv_as_path = "spirv-as"
        formatter.spirv_dis_path = "spirv-dis"

        with mock.patch("tempfile.NamedTemporaryFile") as mock_tempfile, mock.patch(
            "subprocess.run"
        ) as mock_run, mock.patch("os.unlink"):

            mock_tempfile.return_value.__enter__.return_value.name = "temp.spvasm"

            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "formatted_spirv"

            result = formatter._format_spirv("code")
            assert result == "formatted_spirv"

            mock_run.side_effect = [
                mock.MagicMock(returncode=1),  # spirv-as fails
                mock.MagicMock(returncode=0),  # spirv-dis succeeds
            ]

            result = formatter._format_spirv("code")
            assert result == "readable_code"

    def test_make_spirv_readable(self):
        formatter = CodeFormatter()

        spirv_code = """OpCapability Shader
OpFunction
OpLabel
OpStore
OpFunctionEnd
"""

        expected = """OpCapability Shader
OpFunction
  OpLabel
    OpStore
OpFunctionEnd"""

        formatted = formatter._make_spirv_readable(spirv_code).strip()
        formatted_lines = [line.rstrip() for line in formatted.split("\n")]
        expected_lines = [line.rstrip() for line in expected.split("\n")]

        assert formatted_lines == expected_lines

    def test_validate_spirv(self):
        formatter = CodeFormatter()
        formatter.has_spirv_tools = False

        valid, msg = formatter.validate_spirv("code")
        assert valid is False
        assert "not available" in msg

        formatter.has_spirv_tools = True
        formatter.spirv_as_path = "spirv-as"
        formatter.spirv_val_path = "spirv-val"

        with mock.patch("tempfile.NamedTemporaryFile") as mock_tempfile, mock.patch(
            "subprocess.run"
        ) as mock_run, mock.patch("os.unlink"):

            mock_tempfile.return_value.__enter__.return_value.name = "temp.spvasm"

            mock_run.return_value.returncode = 0

            valid, msg = formatter.validate_spirv("code")
            assert valid is True
            assert "Valid" in msg

            mock_run.side_effect = [
                mock.MagicMock(returncode=1, stderr="Assembly error"),  # spirv-as fails
                mock.MagicMock(returncode=0),  # spirv-val succeeds
            ]

            valid, msg = formatter.validate_spirv("code")
            assert valid is False
            assert "Assembly failed" in msg

            mock_run.side_effect = [
                mock.MagicMock(returncode=0),  # spirv-as succeeds
                mock.MagicMock(
                    returncode=1, stderr="Validation error"
                ),  # spirv-val fails
            ]

            valid, msg = formatter.validate_spirv("code")
            assert valid is False
            assert "Validation failed" in msg


def test_format_file():
    with mock.patch("builtins.open", mock.mock_open(read_data="code")), mock.patch(
        "crosstl.formatter.CodeFormatter.format_code", return_value="formatted_code"
    ):

        assert format_file("shader.hlsl") is True

    with mock.patch("builtins.open", side_effect=Exception("File error")):
        assert format_file("shader.hlsl") is False


def test_format_shader_code():
    with mock.patch("crosstl.formatter.CodeFormatter") as MockFormatter:
        mock_instance = MockFormatter.return_value
        mock_instance.format_code.return_value = "formatted_code"

        assert format_shader_code("code", "metal") == "formatted_code"
        assert format_shader_code("code", "msl") == "formatted_code"
        assert format_shader_code("code", "directx") == "formatted_code"
        assert format_shader_code("code", "dx") == "formatted_code"
        assert format_shader_code("code", "dx11") == "formatted_code"
        assert format_shader_code("code", "dx12") == "formatted_code"
        assert format_shader_code("code", "d3d11") == "formatted_code"
        assert format_shader_code("code", "d3d12") == "formatted_code"
        assert format_shader_code("code", "opengl") == "formatted_code"
        assert format_shader_code("code", "ogl") == "formatted_code"
        assert format_shader_code("code", "webgl") == "formatted_code"
        assert format_shader_code("code", "webgl2") == "formatted_code"
        assert format_shader_code("code", "essl") == "formatted_code"
        assert format_shader_code("code", "glsl-es") == "formatted_code"
        assert format_shader_code("code", "wgsl") == "formatted_code"
        assert format_shader_code("code", "webgpu") == "formatted_code"
        assert format_shader_code("code", "vulkan") == "formatted_code"
        assert format_shader_code("code", "rs") == "formatted_code"
        assert format_shader_code("code", "cu") == "formatted_code"
        assert format_shader_code("code", "slangh") == "formatted_code"
        assert format_shader_code("code", " HLSL ") == "formatted_code"
        assert format_shader_code("code", ".hlsl") == "formatted_code"
        assert format_shader_code("code", "out.HLSL") == "formatted_code"
        assert format_shader_code("code", "shader.frag") == "formatted_code"
        assert format_shader_code("code", "shader.webgl.glsl") == "formatted_code"
        assert format_shader_code("code", "shader.wgsl") == "formatted_code"
        assert format_shader_code("code", "shader.msl") == "formatted_code"
        assert format_shader_code("code", ".spvasm") == "formatted_code"
        assert format_shader_code("code", "kernel.cuda") == "formatted_code"
        assert format_shader_code("code", "target.rust") == "formatted_code"
        assert format_shader_code("code", "module.slangh") == "formatted_code"
        assert format_shader_code("code", ".hip") == "formatted_code"

        format_shader_code("code", "metal", "output.metal")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.METAL, "output.metal"
        )

        format_shader_code("code", "directx", "output.hlsl")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.HLSL, "output.hlsl"
        )

        format_shader_code("code", "opengl", "output.glsl")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.GLSL, "output.glsl"
        )

        format_shader_code("code", "webgl", "output.webgl.glsl")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.GLSL, "output.webgl.glsl"
        )

        format_shader_code("code", "wgsl", "output.wgsl")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.WGSL, "output.wgsl"
        )

        format_shader_code("code", "vulkan", "output.spvasm")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.SPIRV, "output.spvasm"
        )

        format_shader_code("code", "shader.frag", "output.frag")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.GLSL, "output.frag"
        )

        format_shader_code("code", ".hlsl", "output.hlsl")
        mock_instance.format_code.assert_called_with(
            "code", ShaderLanguage.HLSL, "output.hlsl"
        )


@pytest.mark.parametrize(
    ("language", "expected_base_style"),
    [
        (ShaderLanguage.HLSL, "Microsoft"),
        (ShaderLanguage.GLSL, "Google"),
        (ShaderLanguage.METAL, "LLVM"),
        (ShaderLanguage.SLANG, "Microsoft"),
        (ShaderLanguage.CUDA, "Google"),
        (ShaderLanguage.HIP, "Google"),
    ],
)
def test_clang_formatter_disables_include_sorting(
    monkeypatch, language, expected_base_style
):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return mock.MagicMock(returncode=0)

    monkeypatch.setattr("crosstl.formatter.subprocess.run", run)
    formatter = CodeFormatter(clang_format_path="clang-format")
    formatter.format_code("void main() {}\n", language=language)

    style = json.loads(
        next(arg[len("-style=") :] for arg in commands[0] if arg.startswith("-style="))
    )
    expected_style = {
        "BasedOnStyle": expected_base_style,
        "SortIncludes": False,
    }
    assert style == expected_style


LONG_RUST_ATTRIBUTE = (
    "#[spirv(tessellation_evaluation(triangles, spacing_fraction_even, "
    "vertex_order_ccw, point_mode))]"
)


def test_rust_is_never_given_to_clang_format(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return mock.MagicMock(returncode=0, stdout="formatted")

    monkeypatch.setattr("crosstl.formatter.subprocess.run", run)
    formatter = CodeFormatter(clang_format_path="clang-format")
    formatter.rustfmt_path = "rustfmt"
    assert formatter.format_code("fn f() {}", language="rust") == "formatted"
    assert [command[0] for command in commands] == ["rustfmt"]

    formatter.rustfmt_path = None
    code = LONG_RUST_ATTRIBUTE + "\npub fn main() {}\n"
    assert formatter.format_code(code, language="rust") == code
    assert len(commands) == 1


def test_rustfmt_keeps_attributes_and_leaves_invalid_code_alone():
    if shutil.which("rustfmt") is None:
        pytest.skip("rustfmt is not installed")
    formatter = CodeFormatter()
    code = LONG_RUST_ATTRIBUTE + "\npub fn main() { let x : u32 = 1; }\n"
    formatted = formatter.format_code(code, language="rust")
    if formatted == code:
        pytest.skip("the rustfmt on PATH is a rustup proxy without its component")
    assert "\\" not in formatted
    assert "    let x: u32 = 1;\n" in formatted

    broken = "fn f( {\n"
    assert formatter.format_code(broken, language="rust") == broken


@pytest.mark.parametrize("backend", ["hip", "cuda"])
def test_formatted_translation_preserves_generated_include_order(tmp_path, backend):
    if shutil.which("clang-format") is None:
        pytest.skip("clang-format is not installed")

    probe = tmp_path / "probe.cgl"
    probe.write_text(
        """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
        }
    }
}
""",
        encoding="utf-8",
    )

    unformatted = crosstl.translate(str(probe), backend=backend, format_output=False)
    formatted = crosstl.translate(str(probe), backend=backend, format_output=True)

    unformatted_includes = [
        line for line in unformatted.splitlines() if line.startswith("#include ")
    ]
    formatted_includes = [
        line for line in formatted.splitlines() if line.startswith("#include ")
    ]
    assert unformatted_includes
    assert formatted_includes == unformatted_includes
