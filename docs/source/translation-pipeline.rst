Translation Pipeline
====================

The public ``crosstl.translate`` function is a thin orchestration layer around
two registries: source frontends in ``crosstl.translator.source_registry`` and
target code generators in ``crosstl.translator.codegen.registry``.

Pipeline steps
--------------

1. Register built-in source frontends with ``register_default_sources()``.
2. Discover backend plugin specs with ``discover_backend_plugins()``.
3. Select the source frontend by input file extension.
4. Parse source text into a source AST.
5. If the input is not CrossGL and the requested target is not CrossGL, emit an
   intermediate CrossGL program and parse that into the canonical AST.
6. Resolve the target backend through the backend registry.
7. Generate target source from the canonical AST.
8. Optionally format and save the generated source.

Frontend
--------

The CrossGL lexer and parser produce the canonical AST in
``crosstl.translator.ast``. That AST represents shader stages, declarations,
statements, expressions, resources, attributes, and backend-specific metadata.
See :doc:`lexer` and :doc:`ast`.

Source selection
----------------

``SOURCE_REGISTRY.get_by_extension(path)`` maps the input extension to a
``SourceSpec``. Each spec owns a lazy lexer/parser loader so importing
``crosstl`` does not eagerly import every backend.

CrossGL as the interchange form
-------------------------------

Native source frontends can provide a reverse code generator that emits
CrossGL. CrossGL then becomes the interchange form for native-to-native
translation. For example, HLSL-to-Metal is handled as HLSL AST to CrossGL text,
then CrossGL AST to Metal.

Target dispatch
---------------

``get_codegen(backend)`` resolves the requested backend name or alias and
instantiates the registered code generator class. Generators consume the
canonical CrossGL AST and return target source text.

Validation and formatting
-------------------------

The parser finalizes shader nodes through validation hooks such as constant
buffer validation. After generation, ``format_shader_code`` can format target
source when a formatter is available for that backend.

Generating multiple GLSL kernels
--------------------------------

Use ``translate_artifacts`` for a source file that declares multiple compute
kernels. It imports the file once and returns one GLSL artifact per kernel in
source order. Use ``translate_entries`` to choose a subset and its order.

.. code-block:: python

   import crosstl

   if __name__ == "__main__":
       for artifact in crosstl.translate_artifacts("kernels.cu", "glsl", max_workers=4):
           print(artifact.entry_point, len(artifact.code))

The default is one worker. A larger ``max_workers`` lets the built-in GLSL
generator render separate entries in parallel after shared lowering. The
translator keeps formatting and word-layout retries in the caller. Whole-file
translations and custom generators stay in the caller as well.

The pool uses Python's multiprocessing start method. Use an importable main
module and guard its entry point as shown. Account for the memory used by
worker processes when choosing a limit. For short jobs, process startup can
take longer than generation.
