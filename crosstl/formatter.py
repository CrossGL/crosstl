"""Formatting helpers for generated shader and compute source code."""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class ShaderLanguage(Enum):
    """Supported shader languages for formatting"""

    HLSL = "hlsl"
    GLSL = "glsl"
    METAL = "metal"
    SPIRV = "spirv"
    SLANG = "slang"
    MOJO = "mojo"
    RUST = "rust"
    CUDA = "cuda"
    HIP = "hip"
    OPENCL = "opencl"
    WGSL = "wgsl"
    UNKNOWN = "unknown"


class CodeFormatter:
    """Formats shader code using appropriate external tools"""

    def __init__(self, clang_format_path=None, spirv_tools_path=None):
        self.clang_format_path = clang_format_path or shutil.which("clang-format")
        self.rustfmt_path = shutil.which("rustfmt")
        self.spirv_as_path = spirv_tools_path or shutil.which("spirv-as")
        self.spirv_dis_path = spirv_tools_path or shutil.which("spirv-dis")
        self.spirv_val_path = spirv_tools_path or shutil.which("spirv-val")

        self.has_clang = bool(self.clang_format_path)
        self.has_spirv_tools = bool(self.spirv_as_path and self.spirv_dis_path)

        if not self.has_clang:
            logger.warning(
                "clang-format not found. Install it for C-like shader formatting."
            )
        if not self.has_spirv_tools:
            logger.warning(
                "SPIRV-Tools not found. Install them for proper SPIR-V handling."
            )

    def detect_language(self, file_path):
        ext = Path(file_path).suffix.lower()

        if ext in [".hlsl", ".hlsli", ".fx", ".fxh"]:
            return ShaderLanguage.HLSL
        elif ext in [
            ".glsl",
            ".vert",
            ".vsh",
            ".vertex",
            ".frag",
            ".fsh",
            ".fragment",
            ".comp",
            ".cs",
            ".csh",
            ".compute",
            ".geom",
            ".gs",
            ".gsh",
            ".geometry",
            ".tese",
            ".tes",
            ".tesc",
            ".tcs",
            ".mesh",
            ".task",
            ".rgen",
            ".rint",
            ".rahit",
            ".rchit",
            ".rmiss",
            ".rcall",
        ]:
            return ShaderLanguage.GLSL
        elif ext in [".metal", ".msl"]:
            return ShaderLanguage.METAL
        elif ext in [".spvasm", ".vulkan"]:
            return ShaderLanguage.SPIRV
        elif ext in [".wgsl"]:
            return ShaderLanguage.WGSL
        elif ext in [".slang", ".slangh"]:
            return ShaderLanguage.SLANG
        elif ext in [".mojo"]:
            return ShaderLanguage.MOJO
        elif ext in [".rs", ".rust"]:
            return ShaderLanguage.RUST
        elif ext in [".cu", ".cuh", ".cuda"]:
            return ShaderLanguage.CUDA
        elif ext in [".hip"]:
            return ShaderLanguage.HIP
        elif ext in [".cl"]:
            return ShaderLanguage.OPENCL
        else:
            return ShaderLanguage.UNKNOWN

    def format_code(self, code, language=None, file_path=None):
        if language is None and file_path:
            language = self.detect_language(file_path)

        if isinstance(language, str):
            try:
                language = ShaderLanguage(language)
            except ValueError:
                language = ShaderLanguage.UNKNOWN

        if language in [
            ShaderLanguage.HLSL,
            ShaderLanguage.GLSL,
            ShaderLanguage.METAL,
            ShaderLanguage.SLANG,
            ShaderLanguage.CUDA,
            ShaderLanguage.HIP,
            ShaderLanguage.OPENCL,
        ]:
            return self._format_with_clang(code, language)
        elif language == ShaderLanguage.SPIRV:
            return self._format_spirv(code)
        elif language == ShaderLanguage.RUST:
            return self._format_rust(code)
        elif language in [ShaderLanguage.MOJO, ShaderLanguage.WGSL]:
            return code
        else:
            logger.warning(f"No formatter available for {language}")
            return code

    def _format_with_clang(self, code, language):
        if not self.has_clang:
            logger.warning("clang-format not available for code formatting")
            return code

        style_map = {
            ShaderLanguage.HLSL: "Microsoft",
            ShaderLanguage.GLSL: "Google",
            ShaderLanguage.METAL: "LLVM",
            ShaderLanguage.SLANG: "Microsoft",
            ShaderLanguage.CUDA: "Google",
            ShaderLanguage.HIP: "Google",
            ShaderLanguage.OPENCL: "Google",
        }
        # The generated #include order is significant (hipcc needs hip_runtime.h first).
        # false rather than Never: clang-format 12 and older reject Never here.
        style_config = {
            "BasedOnStyle": style_map.get(language, "LLVM"),
            "SortIncludes": False,
        }
        if (
            "// crosstl-resource-origin:" in code
            or "// crosstl-resource-storage:" in code
            or "// crosstl-frozen-specializations:" in code
            or "// crosstl-metadata-preconditions:" in code
            or "// crosstl-immutable-storage:" in code
            or "// crosstl-dispatch-region:" in code
            or "// crosstl-combined-samplers:" in code
            or "// crosstl-fixed-samplers:" in code
            or "// crosstl-buffer-sizes:" in code
            or "// crosstl-buffer-textures:" in code
            or "// crosstl-function-tables:" in code
            or "// CrossGL resource metadata:" in code
        ):
            # Structured provenance and resource metadata must remain single
            # parseable comment lines; clang-format would otherwise reflow them.
            style_config["CommentPragmas"] = "^ (IWYU pragma:|crosstl-resource-origin:|crosstl-resource-storage:|crosstl-frozen-specializations:|crosstl-metadata-preconditions:|crosstl-immutable-storage:|crosstl-dispatch-region:|crosstl-combined-samplers:|crosstl-fixed-samplers:|crosstl-buffer-sizes:|crosstl-buffer-textures:|crosstl-function-tables:|CrossGL resource metadata:)"
        style = json.dumps(style_config)

        try:
            ext_map = {
                ShaderLanguage.HLSL: ".hlsl",
                ShaderLanguage.GLSL: ".glsl",
                ShaderLanguage.METAL: ".metal",
                ShaderLanguage.SLANG: ".slang",
                ShaderLanguage.CUDA: ".cu",
                ShaderLanguage.HIP: ".hip",
                ShaderLanguage.OPENCL: ".cl",
            }
            ext = ext_map.get(language, ".txt")

            with tempfile.NamedTemporaryFile(
                suffix=ext, mode="w+", delete=False
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(code)

            cmd = [self.clang_format_path, "-style=" + style, "-i", tmp_path]
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                logger.error(f"clang-format failed: {result.stderr}")
                return code

            with open(tmp_path) as f:
                formatted_code = f.read()

            return formatted_code
        except Exception as e:
            logger.error(f"Error formatting with clang-format: {e}")
            return code
        finally:
            if "tmp_path" in locals():
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def _format_rust(self, code):
        """Format with rustfmt, or leave the code as it is.

        clang-format has no Rust mode. It reads an attribute as a preprocessor directive and continues a long one
        with a backslash, which is not Rust.
        """
        if not self.rustfmt_path:
            return code
        try:
            result = subprocess.run(
                [self.rustfmt_path, "--edition", "2021", "--emit", "stdout"],
                input=code,
                capture_output=True,
                text=True,
            )
        except OSError as e:
            logger.error(f"Error formatting with rustfmt: {e}")
            return code
        if result.returncode != 0:
            logger.warning(f"rustfmt left the code unformatted: {result.stderr}")
            return code
        return result.stdout

    def _format_spirv(self, code):
        if not self.has_spirv_tools:
            logger.warning("SPIRV-Tools not available for SPIR-V formatting")
            return code

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".spvasm", mode="w+", delete=False
            ) as tmp_in:
                tmp_in_path = tmp_in.name
                tmp_in.write(code)

            tmp_out_path = tmp_in_path + ".spv"

            assemble_cmd = [self.spirv_as_path, tmp_in_path, "-o", tmp_out_path]
            result = subprocess.run(assemble_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                logger.error(f"spirv-as failed: {result.stderr}")
                return self._make_spirv_readable(code)

            disassemble_cmd = [self.spirv_dis_path, tmp_out_path, "--no-color"]
            result = subprocess.run(disassemble_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                logger.error(f"spirv-dis failed: {result.stderr}")
                return self._make_spirv_readable(code)

            return result.stdout
        except Exception as e:
            logger.error(f"Error formatting SPIR-V: {e}")
            return self._make_spirv_readable(code)
        finally:
            for path in [tmp_in_path, tmp_out_path]:
                if "path" in locals():
                    try:
                        os.unlink(path)
                    except Exception:
                        pass

    def _make_spirv_readable(self, code):
        """Make SPIR-V code more readable without external tools."""
        lines = code.split("\n")
        result = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line == "OpCapability Shader":
                result.append(line)
            elif line == "OpFunction":
                result.append(line)
            elif line == "OpLabel":
                result.append("  " + line)
            elif line == "OpStore":
                result.append("    " + line)
            elif line == "OpFunctionEnd":
                result.append(line)
            else:
                if any(keyword in line for keyword in ["OpFunction", "OpLabel"]):
                    result.append(line)
                elif "OpFunctionEnd" in line:
                    result.append(line)
                else:
                    result.append("  " + line)

        return "\n".join(result)

    def validate_spirv(self, code):
        if not self.has_spirv_tools:
            logger.warning("SPIRV-Tools not available for validation")
            return False, "SPIRV-Tools not available"

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".spvasm", mode="w+", delete=False
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(code)

            assemble_cmd = [
                self.spirv_as_path,
                "--target-env",
                "vulkan1.0",
                tmp_path,
                "-o",
                tmp_path + ".spv",
            ]
            result = subprocess.run(assemble_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                return False, f"Assembly failed: {result.stderr}"

            validate_cmd = [self.spirv_val_path, tmp_path + ".spv"]
            result = subprocess.run(validate_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                return False, f"Validation failed: {result.stderr}"

            return True, "Valid SPIR-V code"
        except Exception as e:
            return False, f"Error validating SPIR-V: {e}"
        finally:
            if "tmp_path" in locals():
                try:
                    os.unlink(tmp_path)
                    os.unlink(tmp_path + ".spv")
                except Exception:
                    pass


def format_file(file_path, language=None):
    """Format a shader file in-place."""
    formatter = CodeFormatter()

    try:
        with open(file_path) as f:
            code = f.read()

        formatted_code = formatter.format_code(code, language, file_path)

        with open(file_path, "w") as f:
            f.write(formatted_code)

        return True
    except Exception as e:
        logger.error(f"Error formatting file {file_path}: {e}")
        return False


# Helper function to be called from _crosstl.py
def format_shader_code(code, backend, output_path=None):
    """Format shader code based on backend."""
    if not backend:
        return code

    backend_key = backend.strip().lower()
    if backend_key in ["cgl", "crossgl"]:
        return code

    # Map backend to language
    language_map = {
        "metal": ShaderLanguage.METAL,
        "msl": ShaderLanguage.METAL,
        "directx": ShaderLanguage.HLSL,
        "hlsl": ShaderLanguage.HLSL,
        "dx": ShaderLanguage.HLSL,
        "dx11": ShaderLanguage.HLSL,
        "dx12": ShaderLanguage.HLSL,
        "d3d11": ShaderLanguage.HLSL,
        "d3d12": ShaderLanguage.HLSL,
        "opengl": ShaderLanguage.GLSL,
        "glsl": ShaderLanguage.GLSL,
        "ogl": ShaderLanguage.GLSL,
        "webgl": ShaderLanguage.GLSL,
        "webgl2": ShaderLanguage.GLSL,
        "essl": ShaderLanguage.GLSL,
        "glsl-es": ShaderLanguage.GLSL,
        "wgsl": ShaderLanguage.WGSL,
        "webgpu": ShaderLanguage.WGSL,
        "vulkan": ShaderLanguage.SPIRV,
        "spirv": ShaderLanguage.SPIRV,
        "spv": ShaderLanguage.SPIRV,
        "mojo": ShaderLanguage.MOJO,
        "rust": ShaderLanguage.RUST,
        "rs": ShaderLanguage.RUST,
        "cuda": ShaderLanguage.CUDA,
        "cu": ShaderLanguage.CUDA,
        "hip": ShaderLanguage.HIP,
        "opencl": ShaderLanguage.OPENCL,
        "cl": ShaderLanguage.OPENCL,
        "slang": ShaderLanguage.SLANG,
        "slangh": ShaderLanguage.SLANG,
    }
    extension_language_map = {
        ".hlsl": ShaderLanguage.HLSL,
        ".hlsli": ShaderLanguage.HLSL,
        ".fx": ShaderLanguage.HLSL,
        ".fxh": ShaderLanguage.HLSL,
        ".glsl": ShaderLanguage.GLSL,
        ".vert": ShaderLanguage.GLSL,
        ".vsh": ShaderLanguage.GLSL,
        ".vertex": ShaderLanguage.GLSL,
        ".frag": ShaderLanguage.GLSL,
        ".fsh": ShaderLanguage.GLSL,
        ".fragment": ShaderLanguage.GLSL,
        ".comp": ShaderLanguage.GLSL,
        ".cs": ShaderLanguage.GLSL,
        ".csh": ShaderLanguage.GLSL,
        ".compute": ShaderLanguage.GLSL,
        ".geom": ShaderLanguage.GLSL,
        ".gs": ShaderLanguage.GLSL,
        ".gsh": ShaderLanguage.GLSL,
        ".geometry": ShaderLanguage.GLSL,
        ".tese": ShaderLanguage.GLSL,
        ".tes": ShaderLanguage.GLSL,
        ".tesc": ShaderLanguage.GLSL,
        ".tcs": ShaderLanguage.GLSL,
        ".mesh": ShaderLanguage.GLSL,
        ".task": ShaderLanguage.GLSL,
        ".rgen": ShaderLanguage.GLSL,
        ".rint": ShaderLanguage.GLSL,
        ".rahit": ShaderLanguage.GLSL,
        ".rchit": ShaderLanguage.GLSL,
        ".rmiss": ShaderLanguage.GLSL,
        ".rcall": ShaderLanguage.GLSL,
        ".metal": ShaderLanguage.METAL,
        ".msl": ShaderLanguage.METAL,
        ".spvasm": ShaderLanguage.SPIRV,
        ".vulkan": ShaderLanguage.SPIRV,
        ".mojo": ShaderLanguage.MOJO,
        ".rs": ShaderLanguage.RUST,
        ".rust": ShaderLanguage.RUST,
        ".cu": ShaderLanguage.CUDA,
        ".cuh": ShaderLanguage.CUDA,
        ".cuda": ShaderLanguage.CUDA,
        ".hip": ShaderLanguage.HIP,
        ".cl": ShaderLanguage.OPENCL,
        ".wgsl": ShaderLanguage.WGSL,
        ".slang": ShaderLanguage.SLANG,
        ".slangh": ShaderLanguage.SLANG,
    }

    language = language_map.get(backend_key)
    if language is None:
        extension = (
            backend_key if backend_key.startswith(".") else Path(backend_key).suffix
        )
        language = extension_language_map.get(extension)
    formatter = CodeFormatter()

    return formatter.format_code(code, language, output_path)


# Function that's being patched in tests but doesn't exist
def format_code(code, language=None, file_path=None):
    """Format code using the CodeFormatter

    This is a convenience function used by format_shader_code

    Args:
        code: The shader code to format
        language: ShaderLanguage enum or string
        file_path: Optional file path for language detection

    Returns:
        Formatted code string
    """
    formatter = CodeFormatter()
    return formatter.format_code(code, language, file_path)
