# CrossTL

[![Tests](https://github.com/CrossGL/crosstl/actions/workflows/full-tests.yml/badge.svg?branch=main)](https://github.com/CrossGL/crosstl/actions/workflows/full-tests.yml)
[![Coverage run](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml/badge.svg?branch=main)](https://github.com/CrossGL/crosstl/blob/coverage/COVERAGE.md)
[![PyPI](https://img.shields.io/pypi/v/crosstl)](https://pypi.org/project/crosstl/)
[![Python versions](https://img.shields.io/pypi/pyversions/crosstl)](https://pypi.org/project/crosstl/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/CrossGL/crosstl/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15826974.svg)](https://doi.org/10.5281/zenodo.15826974)

CrossTL is an open-source translator for GPU shaders and compute kernels. It reads and writes GLSL, HLSL, Metal,
SPIR-V, WGSL, CUDA, HIP, OpenCL C, Slang, Rust and Mojo, and goes through one small intermediate language, CrossGL,
that you can also write yourself.

- **One intermediate language.** Each source language has a frontend and each target has a code generator, and they
  meet in CrossGL, so no language pair needs a translator of its own.
- **Measured coverage.** CI checks translations of each language's features with its reference compiler or validator,
  runs many of them, and [publishes the gaps it finds](#coverage).
- **Designed to fail closed.** A construct CrossTL cannot translate should raise a diagnostic that names it. Wrong output
  or a placeholder is a bug.
- **Files or whole repositories.** Use the Python API, the command line, or the
  [project workflow](#porting-a-repository), which writes a report of what was translated and what is left to do.

[Installation](#installation) · [Quickstart](#quickstart) · [Languages](#supported-languages) ·
[Coverage](#coverage) · [Porting a repository](#porting-a-repository) · [Documentation](#documentation) ·
[Contributing](#contributing)

## Installation

```bash
pip install crosstl
```

CrossTL needs Python 3.11 or later, and translating needs no other tool. To validate the generated code you need the
target's own compiler or validator, which CrossTL does not install; `crosstl doctor` lists the ones it can find.

## Quickstart

Save this compute kernel as `saxpy.cgl`:

```glsl
shader Saxpy {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* x;
        buffer float* y;
        uniform float a;

        void main() {
            uint i = gl_GlobalInvocationID.x;
            y[i] = a * x[i] + y[i];
        }
    }
}
```

Translate it from the command line, where the target comes from the output file's extension or from `--backend`:

```bash
crosstl saxpy.cgl -o saxpy.metal
crosstl saxpy.cgl -o saxpy.hlsl
crosstl translate saxpy.cgl --backend vulkan --output -
```

`saxpy.metal` then holds:

```cpp
#include <metal_stdlib>
using namespace metal;

// Compute Shader
kernel void kernel_main(uint3 thread_position_in_grid
                        [[thread_position_in_grid]],
                        device float *x [[buffer(0)]],
                        device float *y [[buffer(1)]],
                        constant float &a [[buffer(2)]]) {
  uint i = thread_position_in_grid.x;
  y[i] = a * x[i] + y[i];
}
```

The same from Python. A native shader, such as an HLSL file of your own, works like a CrossGL one:

```python
import crosstl

metal = crosstl.translate("saxpy.cgl", backend="metal")
crosstl.translate("saxpy.cgl", backend="wgsl", save_shader="saxpy.wgsl")

glsl = crosstl.translate("blur.hlsl", backend="opengl")
crossgl = crosstl.translate("blur.hlsl", backend="cgl")  # the CrossGL it imports to
```

The [quickstart guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/quickstart.rst) goes further, and
[`examples/`](https://github.com/CrossGL/crosstl/tree/main/examples) has larger CrossGL programs.

## Supported languages

| Language | `backend` | Output | Input | Checked with | Run in CI on |
|---|---|---|---|---|---|
| GLSL | `opengl` | yes | yes | glslang | Mesa llvmpipe and lavapipe |
| HLSL | `directx` | yes | yes | DXC | Direct3D 12 WARP, Mesa lavapipe |
| Metal | `metal` | yes | yes | Apple's Metal compiler | Apple GPU |
| SPIR-V assembly | `vulkan` | yes | yes | spirv-val | Mesa lavapipe |
| WGSL | `wgsl` | yes | yes | naga and Tint | Mesa lavapipe |
| GLSL ES 3.00 (WebGL 2) | `webgl` | yes | yes | glslang | linked only, Mesa llvmpipe |
| Slang | `slang` | yes | yes | slangc | Mesa lavapipe |
| Rust (rust-gpu) | `rust` | yes | yes | rust-gpu | Mesa lavapipe |
| CUDA | `cuda` | yes | yes | nvcc | not run |
| HIP | `hip` | yes | yes | hipcc | not run |
| Mojo | `mojo` | yes | yes | Mojo compiler | not run |
| OpenCL C | `opencl` | yes | yes | Clang 18 | not run |

- "Yes" means the direction exists and is measured, not that it is complete. [Coverage](#coverage) says how much of
  each language works.
- OpenCL C output writes compute kernels. Coverage compiles probes with Clang for SPIR and lists unsupported
  and untested features separately.
- A target can only hold what its language can express. WebGL 2 has no compute shaders, for example, so `webgl` refuses
  the kernel above.
- `glsl`, `hlsl`, `msl` and `spirv` work as backend names too. `gles` writes GLSL ES 3.x for OpenGL ES, and `cgl` writes
  CrossGL. [Backend support](https://github.com/CrossGL/crosstl/blob/main/docs/source/backend-support.rst) lists every
  alias and file extension.

## Coverage

![CrossTL coverage per language and direction](https://raw.githubusercontent.com/CrossGL/crosstl/coverage/coverage.svg)

The [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml) redraws this chart from
measurements of `main`, and the commit it measured is in the top right corner. Feature lists come from pinned upstream
specifications and compiler tables. CrossTL translates a generated probe of each feature, and the language's reference
tool checks the result. The score is supported / (supported + refused + wrong); features without a usable probe count
as untested and are left out.

What a score does and does not tell you:

- **It covers single features, not whole programs.** 100 % means that every probed feature translated on its own. Real
  shaders combine features and do worse. CrossTL is also tested on a
  [corpus of third-party shaders](https://github.com/CrossGL/crosstl/tree/main/tests/conformance/corpus), where most
  of the GLSL, HLSL and SPIR-V files translate, but most of the Metal and CUDA kernels from machine-learning projects
  do not yet.
- **"Executed" is stronger than "compile-only".** An executed probe ran and computed what the native probe computes, and a
  linked one was accepted by Mesa's OpenGL or OpenGL ES driver. In a compile-only row, only the compiler checked the
  result.
- **The CrossGL IR row** measures how many of the features of all the measured output languages CrossGL can express.

[COVERAGE.md](https://github.com/CrossGL/crosstl/blob/coverage/COVERAGE.md) has the numbers, the score of each language
pair and the gaps behind it, and each language has
[a page of its own](https://github.com/CrossGL/crosstl/blob/coverage/languages/index.md). Validate and test translated
code before you ship it.

## How it works

```text
 .hlsl .metal .glsl .cu ...                                        .glsl .hlsl .metal .spvasm .wgsl ...
 native source --> frontend --> CrossGL source --> CrossGL parser --> code generator --> target source
                   (parse and                      (AST and types)     (one per target)
                    import)
```

Each source language has a frontend in `crosstl/backend/` that parses it and writes CrossGL. The CrossGL parser in
`crosstl/translator/` builds one typed AST, and every code generator in `crosstl/translator/codegen/` reads it. The
[translation pipeline](https://github.com/CrossGL/crosstl/blob/main/docs/source/translation-pipeline.rst) page has the
details.

## Porting a repository

For a project with many shader or kernel sources, scan it before writing anything, then translate it and check the
report:

```bash
python -m crosstl scan path/to/repo --target metal --output scan-report.json
python -m crosstl translate-project path/to/repo --target metal --output-dir crosstl-out \
  --report crosstl-out/report.json
python -m crosstl validate-project crosstl-out/report.json --format text
python -m crosstl inspect-report crosstl-out/report.json --format text
```

A relative `--output-dir` is resolved against the project, so the translated files land in
`path/to/repo/crosstl-out/<target>/`, while the report goes to the path you give. It records each translated file with
its diagnostics and provenance. CrossTL translates shader and kernel sources; moving the host code and the build system
to the new API stays manual.

The [project porting guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/porting-guide.rst) covers the
options, and [`demos/`](https://github.com/CrossGL/crosstl/blob/main/demos/README.md) has ports of pinned open-source
shaders, with the limits of what each one checks.

## Documentation

- [Quickstart](https://github.com/CrossGL/crosstl/blob/main/docs/source/quickstart.rst)
- [Project porting guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/porting-guide.rst)
- [Backend support](https://github.com/CrossGL/crosstl/blob/main/docs/source/backend-support.rst) and
  [coverage by language](https://github.com/CrossGL/crosstl/blob/coverage/languages/index.md)
- [Extending CrossTL](https://github.com/CrossGL/crosstl/blob/main/docs/source/extending.rst)
- [All documentation sources](https://github.com/CrossGL/crosstl/tree/main/docs/source), including the architecture
  decision records
- [Changelog](https://github.com/CrossGL/crosstl/blob/main/CHANGELOG.md)

These pages are current for `main`. docs.crossgl.net still serves a copy from May 2026
([#5292](https://github.com/CrossGL/crosstl/issues/5292)).

## Contributing

Contributions are welcome. [CONTRIBUTING.md](https://github.com/CrossGL/crosstl/blob/main/CONTRIBUTING.md) covers setup,
tests and the pull request flow, the [roadmap](https://github.com/CrossGL/crosstl/issues/5396) shows what is left to do,
and issues labelled [good first issue](https://github.com/CrossGL/crosstl/labels/good%20first%20issue) are a good place
to start. Everyone taking part follows the
[code of conduct](https://github.com/CrossGL/crosstl/blob/main/.github/CODE_OF_CONDUCT.md).

- **Bugs and feature requests:** [open an issue](https://github.com/CrossGL/crosstl/issues/new/choose).
- **Questions:** ask in [Discussions](https://github.com/CrossGL/crosstl/discussions) or on
  [Discord](https://discord.com/invite/uyRQKXhcyW).
- **Security problems:** report them privately, as [SECURITY.md](https://github.com/CrossGL/crosstl/blob/main/SECURITY.md)
  describes.

## Citation

If you use CrossTL in your work, cite it with the metadata in
[CITATION.cff](https://github.com/CrossGL/crosstl/blob/main/CITATION.cff); GitHub's "Cite this repository" button
produces BibTeX and APA from it. Each release is archived on Zenodo under
[10.5281/zenodo.15826974](https://doi.org/10.5281/zenodo.15826974).

## License

CrossTL is licensed under the [Apache License 2.0](https://github.com/CrossGL/crosstl/blob/main/LICENSE).
