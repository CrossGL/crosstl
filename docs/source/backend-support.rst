Backend Support
===============

CrossGL Translator keeps source imports and target code generators in separate
registries. A language can be available as an input source, an output target,
or both. The tables below list what is registered; they do not say how much of
each language translates correctly.

Measured coverage
-----------------

CI measures that on every push to ``main`` and nightly. Each feature in a
pinned upstream feature list gets a generated probe, CrossTL translates it, and
the language's reference compiler or validator checks the result. Compute
probes also run, on the GPU or on Mesa's software drivers, where the
translation must compute what the native probe computes: Metal, GLSL and
SPIR-V directly, and HLSL, Slang, WGSL and Rust as the SPIR-V their
reference compilers produce. HLSL probes also run as HLSL on Direct3D 12
WARP on a Windows runner, and a probe that computes something else there is
wrong too. A subgroup operation's probes run as one
workgroup of 64 invocations, with every third one inactive, so a translation
that reads only its own invocation, or every invocation, computes something
else. A translation must also keep the built-ins and decorations, such as
``flat`` or the subgroup size, that the feature needs in the SPIR-V its
compiler produces, or in the AIR for Metal.
`COVERAGE.md <https://github.com/CrossGL/crosstl/blob/coverage/COVERAGE.md>`_
lists the score and every gap for each language and direction, and each row
with gaps has an open issue labelled ``coverage``.

.. image:: https://raw.githubusercontent.com/CrossGL/crosstl/coverage/coverage.svg
   :alt: CrossTL coverage per language and direction

Built-in targets
----------------

.. list-table::
   :header-rows: 1

   * - Target
     - Backend name
     - Aliases
     - Target aliases
     - Target profiles
     - Output extension
   * - DirectX / HLSL
     - ``directx``
     - ``hlsl``, ``dx``
     - ``dx11``, ``dx12``, ``d3d11``, ``d3d12``
     - ``directx-11``, ``directx-12``
     - ``.hlsl``
   * - OpenGL / GLSL
     - ``opengl``
     - ``glsl``, ``ogl``
     - ``gles``, ``opengles``
     - ``opengl-es``
     - ``.glsl``
   * - WebGL / GLSL ES
     - ``webgl``
     - ``webgl2``, ``essl``, ``glsl-es``
     - n/a
     - n/a
     - ``.webgl.glsl``
   * - WebGPU / WGSL
     - ``wgsl``
     - ``webgpu``
     - n/a
     - n/a
     - ``.wgsl``
   * - Metal
     - ``metal``
     - ``metal``, ``msl``
     - n/a
     - n/a
     - ``.metal``
   * - Vulkan SPIR-V
     - ``vulkan``
     - ``spirv``, ``spv``
     - n/a
     - n/a
     - ``.spvasm``
   * - CUDA
     - ``cuda``
     - ``cu``
     - n/a
     - n/a
     - ``.cu``
   * - HIP
     - ``hip``
     - ``hip``
     - n/a
     - n/a
     - ``.hip``
   * - Mojo
     - ``mojo``
     - ``mojo``
     - n/a
     - n/a
     - ``.mojo``
   * - Rust
     - ``rust``
     - ``rust``, ``rs``
     - n/a
     - n/a
     - ``.rs``
   * - Slang
     - ``slang``
     - ``slang``
     - n/a
     - n/a
     - ``.slang``
   * - OpenCL C (compute kernels only)
     - ``opencl``
     - ``cl``, ``opencl-c``
     - n/a
     - n/a
     - ``.cl``

Built-in sources
----------------

Every source below except CrossGL has a reverse generator that emits CrossGL,
so its programs can be translated through CrossGL to the targets above.

.. list-table::
   :header-rows: 1

   * - Source
     - Registry name
     - Extensions
   * - CrossGL
     - ``cgl``
     - ``.cgl``
   * - DirectX / HLSL
     - ``directx``
     - ``.hlsl``, ``.hlsli``, ``.fx``, ``.fxh``
   * - OpenGL / GLSL
     - ``opengl``
     - ``.glsl`` and stage extensions such as ``.vert``, ``.frag``,
       ``.comp``, ``.geom``, ``.tesc``, ``.tese``, ``.mesh``, ``.task`` and
       ``.rgen``
   * - GLSL ES 3.x (WebGL 2, OpenGL ES)
     - ``opengl``, named as ``webgl``, ``webgl2``, ``essl`` or ``glsl-es``
     - the GLSL extensions; ``.webgl.glsl`` when the source backend is named
   * - Metal
     - ``metal``
     - ``.metal``, ``.msl``
   * - Vulkan SPIR-V
     - ``vulkan``
     - ``.spvasm``, ``.spv`` (binary module)
   * - WebGPU / WGSL
     - ``wgsl``, also named as ``webgpu``
     - ``.wgsl``
   * - CUDA
     - ``cuda``
     - ``.cu``, ``.cuh``, ``.cuda``
   * - HIP
     - ``hip``
     - ``.hip``
   * - OpenCL C
     - ``opencl``
     - ``.cl``, ``.opencl``
   * - Mojo
     - ``mojo``
     - ``.mojo``
   * - Rust
     - ``rust``
     - ``.rs``, ``.rust``
   * - Slang
     - ``slang``
     - ``.slang``, ``.slangh``

Output extensions that are not read back
----------------------------------------

Every target also has a source frontend, but one output extension is not read
back as source by its extension alone.

.. list-table::
   :header-rows: 1

   * - Target
     - Output extension
     - Source input behavior
   * - WebGL / GLSL ES
     - ``.webgl.glsl``
     - Not read as source by its extension, so translated output is not imported
       again; pass ``source_backend="webgl"`` (``--source-backend webgl``) to read
       it, or use a GLSL extension such as ``.frag``.

Runtime discovery
-----------------

The public helpers ``crosstl.supported_backends()`` and
``crosstl.supported_sources()`` return the names registered in the current
process. Plugin modules under ``crosstl.backend`` can add more source or target
entries at runtime.
