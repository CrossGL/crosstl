WebGL Backend
=============

The WebGL backend emits WebGL 2.0 compatible GLSL ES from CrossGL. It is
selected through the ``webgl``, ``webgl2``, ``essl``, or ``glsl-es`` target
aliases.

Pipeline
--------

CrossGL output generation is implemented by
``crosstl.translator.codegen.webgl_codegen.WebGLCodeGen``. The generator reuses
the OpenGL GLSL emitter, forces ``#version 300 es``, inserts default precision
qualifiers when they are absent, and rejects shader stages that WebGL cannot
represent.

WebGL source
------------

WebGL 2 shaders are GLSL ES 3.00, a profile of GLSL that the GLSL frontend
reads: their ``#version 300 es`` line defines ``GL_ES`` for the preprocessor
and stays in the imported CrossGL. The source names ``webgl``, ``webgl2``,
``essl`` and ``glsl-es`` select that frontend::

    crosstl.translate("shader.frag", backend="metal", source_backend="webgl")

``.webgl.glsl`` is the extension CrossTL writes WebGL output under, so the
source registry does not read a file with it as source unless the source
backend is named, and a project scan does not import translated output again.

Supported Surface
-----------------

The first WebGL target surface focuses on portable graphics shaders:

* vertex and fragment shader generation
* GLSL ES 3.00 version and precision handling
* stage parameters, return semantics, and struct member semantics inherited
  from the GLSL emitter
* mixed graphics and compute inputs emit the supported vertex/fragment stages
  when present while pure compute inputs still report deterministic diagnostics
* deterministic diagnostics for compute, geometry, tessellation, mesh/task, and
  ray-tracing stages

Storage buffers
---------------

WebGL 2 has no storage buffers. A buffer that the shader only reads, such as the
vertices a Metal vertex function takes as ``const device Vertex*``, an HLSL
``StructuredBuffer`` or a ``readonly buffer`` block in GLSL, becomes a texture
of 32-bit words that ``texelFetch`` reads. The output lists these textures in
its header::

    // crosstl-buffer-textures: {"format":"R32UI","schemaVersion":1,"textures":[{"buffer":"vertices","stride":24,"uniform":"vertices"}]}

``buffer`` is the buffer of the source, ``uniform`` the ``usampler2D`` that
holds it and ``stride`` the size of an element in bytes. The texture holds the
bytes the source program's buffer would hold, row after row. The shader reads
the width of the texture, so any width works:

.. code-block:: javascript

    const width = 1024;
    const words = new Uint32Array(width * Math.ceil(bytes.byteLength / 4 / width));
    new Uint8Array(words.buffer).set(new Uint8Array(bytes));
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, width, words.length / width, 0,
                  gl.RED_INTEGER, gl.UNSIGNED_INT, words);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

Two uniforms with the same ``buffer`` take the same texture: a GLSL block with
members before its runtime array is read through one for each. A shader that asks
for the length of a buffer has a ``uint`` uniform for it, named by ``length``,
which takes the number of whole elements of ``stride`` bytes in the buffer. A
record has no ``uniform`` when the shader reads the length alone. A
buffer that the shader writes and an array of buffers are refused.

Fixed samplers
--------------

A sampler whose state the shader fixes, such as Metal's ``constexpr sampler``,
is bound by the host as in OpenGL output. The ``// crosstl-fixed-samplers:``
header lists its state and its uniforms, for ``gl.createSampler`` and
``gl.bindSampler``. OpenGL ES 3.0 has no border addressing, so a sampler with
``clamp_to_zero`` or ``clamp_to_border`` is refused.

64-bit integers
---------------

GLSL ES 3.00 has no 64-bit integers. Output holds each in a ``uvec2``, the low
word first, as WGSL output does.

Implementation Notes
--------------------

Keep WebGL-specific restrictions in ``WebGLCodeGen`` rather than adding WebGL
conditionals throughout ``GLSLCodeGen``. When a capability becomes safe for
WebGL, promote it with focused WebGL tests in the same change.
