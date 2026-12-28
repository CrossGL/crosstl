#!/usr/bin/env python3
"""Translate every example to every backend its category supports.

A translation passes when it writes fresh, non-trivial output with no leaked
AST node names. A pair in EXPECTED_REJECTIONS must raise the listed diagnostic.
If it now translates, remove that entry so the generated output is tested.
"""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import crosstl
from crosstl.translator.codegen.glsl_stage_entries import OpenGLRepeatedStageEntryError

EXAMPLES_ROOT = Path(__file__).resolve().parent
EXAMPLES_BY_CATEGORY = {
    "graphics": ["SimpleShader.cgl", "PerlinNoise.cgl", "ComplexShader.cgl"],
    "advanced": ["ArrayTest.cgl", "GenericPatternMatching.cgl"],
    "compute": ["ParticleSimulation.cgl"],
    "cross_platform": ["UniversalPBRShader.cgl"],
    "gpu_computing": ["MatrixMultiplication.cgl"],
}
BACKENDS = {
    "metal": ".metal",
    "directx": ".hlsl",
    "opengl": ".glsl",
    "webgl": ".webgl.glsl",
    "wgsl": ".wgsl",
    "vulkan": ".spvasm",
    "rust": ".rs",
    "mojo": ".mojo",
    "cuda": ".cu",
    "hip": ".hip",
    "opencl": ".cl",
    "slang": ".slang",
}
FORBIDDEN_OUTPUT_MARKERS = (
    "AssignmentNode(",
    "BinaryOpNode(",
    "FunctionNode(",
    "IdentifierNode(",
    "MemberAccessNode(",
    "VariableNode(",
)
BACKEND_COMPATIBILITY = {
    "graphics": [
        "metal",
        "directx",
        "opengl",
        "webgl",
        "wgsl",
        "vulkan",
        "rust",
        "mojo",
        "cuda",
        "hip",
        "slang",
        "opencl",
    ],
    "advanced": [
        "metal",
        "directx",
        "opengl",
        "webgl",
        "wgsl",
        "vulkan",
        "rust",
        "mojo",
        "cuda",
        "hip",
        "slang",
        "opencl",
    ],
    "compute": [
        "metal",
        "directx",
        "opengl",
        "webgl",
        "wgsl",
        "vulkan",
        "cuda",
        "hip",
        "opencl",
    ],
    "cross_platform": [
        "metal",
        "directx",
        "opengl",
        "webgl",
        "wgsl",
        "vulkan",
        "rust",
        "mojo",
        "slang",
        "opencl",
    ],
    "gpu_computing": ["cuda", "hip", "mojo", "opencl", "rust", "webgl", "wgsl"],
}
# Match the diagnostic code. A crash or an unrelated refusal always fails the example.
EXPECTED_REJECTIONS = {
    # WebGL has no compute stage.
    (
        "compute",
        "ParticleSimulation",
        "webgl",
    ): "project.translate.webgl-stage-unsupported",
    (
        "gpu_computing",
        "MatrixMultiplication",
        "webgl",
    ): "project.translate.webgl-stage-unsupported",
    # The divergent warp shuffle would need a workgroup barrier in non-uniform control flow.
    (
        "gpu_computing",
        "MatrixMultiplication",
        "wgsl",
    ): "project.translate.wgsl-cuda-warp-intrinsic-unsupported",
    # The resource layouts and buffer pointers in these examples have no rust-gpu lowering.
    **{
        (category, name, "rust"): "project.translate.rust-lowering-unsupported"
        for category, name in (
            ("advanced", "GenericPatternMatching"),
            ("cross_platform", "UniversalPBRShader"),
            ("graphics", "ComplexShader"),
            ("gpu_computing", "MatrixMultiplication"),
        )
    },
    # CUDA, HIP and OpenCL C support kernels only. These examples have graphics stages.
    **{
        (category, name, backend): f"project.translate.{backend}-stage-unsupported"
        for category, name in (
            ("advanced", "ArrayTest"),
            ("advanced", "GenericPatternMatching"),
            ("graphics", "ComplexShader"),
            ("graphics", "PerlinNoise"),
            ("graphics", "SimpleShader"),
        )
        for backend in ("cuda", "hip", "opencl")
    },
    (
        "cross_platform",
        "UniversalPBRShader",
        "opencl",
    ): "project.translate.opencl-stage-unsupported",
    # OpenCL C pads a float3 to 16 bytes where std430 can use the last four bytes for another member.
    (
        "compute",
        "ParticleSimulation",
        "opencl",
    ): "project.translate.opencl-lowering-unsupported",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Directory for the generated files. Defaults to examples/output.",
    )
    return parser.parse_args(argv)


def validate_generated_output(output_file):
    if not output_file.is_file():
        return f"Translator did not write {output_file.name}"
    if output_file.stat().st_size <= 100:
        return "Output file too small"

    output_text = output_file.read_text(encoding="utf-8", errors="replace")
    for marker in FORBIDDEN_OUTPUT_MARKERS:
        if marker in output_text:
            return f"Output contains internal AST representation: {marker}"
    return None


def scheduled_cases():
    for category, examples in EXAMPLES_BY_CATEGORY.items():
        for example in examples:
            for backend in BACKEND_COMPATIBILITY[category]:
                yield category, Path(example).stem, backend


def translate_example(source, backend, output_file):
    """Translate ``source`` to ``output_file`` and return the files written.

    A GLSL compilation unit holds one entry point per stage (GLSL 4.60 section 6.1), so GLSL refuses an example
    with two compute kernels as a whole. Each kernel is then written to its own file, ``<name>.<entry><ext>``.
    """
    try:
        crosstl.translate(str(source), backend=backend, save_shader=str(output_file))
        return [output_file]
    except OpenGLRepeatedStageEntryError as refusal:
        entries = [entry for _stage, entry in refusal.stage_entries]
    outputs = crosstl.translate_entries(str(source), backend, entries)
    if not entries or sorted(outputs) != sorted(entries):
        raise ValueError(f"Expected entry points {entries}, got {list(outputs)}")
    written = []
    for entry, code in outputs.items():
        entry_file = output_file.with_name(f"{source.stem}.{entry}{BACKENDS[backend]}")
        entry_file.write_text(code, encoding="utf-8")
        written.append(entry_file)
    return written


def run_case(category, name, backend, output_root):
    """Return None when the case behaves as expected, else the reason it failed."""
    source = EXAMPLES_ROOT / category / f"{name}.cgl"
    output_file = output_root / backend / category / f"{name}{BACKENDS[backend]}"
    expected = EXPECTED_REJECTIONS.get((category, name, backend))
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        # A previous run can leave valid-looking files behind. Validate all new entries before replacing any.
        with TemporaryDirectory(dir=output_file.parent) as folder:
            written = translate_example(
                source, backend, Path(folder) / output_file.name
            )
            if expected:
                return "This route now translates. Please delete its EXPECTED_REJECTIONS entry."
            for path in written:
                error = validate_generated_output(path)
                if error:
                    return error
            for path in written:
                path.replace(output_file.parent / path.name)
    except Exception as exc:
        code = getattr(exc, "project_diagnostic_code", None)
        if expected and code == expected:
            return None
        failure = f"{type(exc).__name__}: {exc}"
        if expected:
            return (
                f"Expected {expected}, got {code or 'no diagnostic code'} ({failure})"
            )
        return failure
    return None


def main(argv=None):
    args = parse_args(argv)
    output_root = args.output_root or EXAMPLES_ROOT / "output"
    failures = []
    rejections = 0
    total = 0
    for category, name, backend in scheduled_cases():
        total += 1
        error = run_case(category, name, backend, output_root)
        if error:
            failures.append((category, name, backend, error))
            status = "FAILED"
        elif (category, name, backend) in EXPECTED_REJECTIONS:
            rejections += 1
            status = "rejected"
        else:
            status = "ok"
        print(f"{status:8} {backend:8} {category}/{name}")

    passed = total - rejections - len(failures)
    print(
        f"\n{total} translations: {passed} passed, {rejections} rejected as "
        f"expected, {len(failures)} failed"
    )
    for category, name, backend, error in failures:
        print(f"{category}/{name} -> {backend}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
