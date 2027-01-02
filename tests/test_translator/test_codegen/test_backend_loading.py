"""Public target and plugin discovery from a fresh Python interpreter."""

import subprocess
import sys
import textwrap


def _fresh(script, *paths):
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, paths)],
        check=True,
        timeout=120,
    )


def test_metadata_and_translation_only_load_the_selected_generator(tmp_path):
    source = tmp_path / "input.cgl"
    source.write_text("shader test { float f(float x) { return x + 1.0; } }")
    _fresh(
        """
        import sys
        import crosstl
        from crosstl import translate
        from crosstl.translator import codegen
        from crosstl.translator.semantics import rule_table
        from crosstl.translator.semantics.subgroup_rotations import native_wave_rotations
        from crosstl.translator.semantics.texture_operands import COMPARE_BIAS, texture_operand_targets
        from crosstl.translator.semantics.work_graph_nodes import work_graph_targets

        assert rule_table.target_entry(rule_table.FP_IEEE, "opencl").kind == "native"
        assert "WaveRotate" in native_wave_rotations("opencl")
        assert "directx" in work_graph_targets()
        assert {"opengl", "metal", "rust"} <= texture_operand_targets(COMPARE_BIAS)
        assert "rust" in crosstl.supported_backends()
        assert "metal" in crosstl.supported_sources()
        assert "HLSLCodeGen" in dir(codegen)
        assert "directx-12" in codegen.target_profiles("hlsl")
        assert codegen.get_backend_extension("directx-12") == ".hlsl"
        assert codegen.get_backend_extension("test.webgl.glsl") == ".webgl.glsl"
        assert codegen.get_backend_extension("unknown") is None
        assert "crosstl.backend.Rust" not in sys.modules
        assert "crosstl.backend.OpenCL" not in sys.modules
        assert codegen.__name__ + ".directx_codegen" not in sys.modules

        assert "float f(" in translate(sys.argv[1], backend="hlsl", format_output=False)
        assert codegen.__name__ + ".directx_codegen" in sys.modules
        assert codegen.__name__ + ".rust_codegen" not in sys.modules
        from crosstl.translator.codegen import HLSLCodeGen
        spec = codegen.get_backend("dx12")
        assert type(spec) is codegen.BackendSpec
        assert spec.codegen_class is HLSLCodeGen
        assert codegen.register_backend(spec) is spec

        class Replacement:
            pass
        override = codegen.BackendSpec("directx", Replacement)
        codegen.register_backend(override, overwrite=True)
        assert codegen.get_backend("dx12") is override
        assert codegen.HLSLCodeGen is HLSLCodeGen
        from crosstl.translator.codegen import *
        assert HLSLCodeGen is spec.codegen_class
        assert RustCodeGen is codegen.get_backend("rs").codegen_class
        assert all(type(item) is codegen.BackendSpec for item in codegen.BACKEND_REGISTRY.all())
        """,
        source,
    )


def test_cuda_record_views_use_metal_layout_without_loading_the_source_parser(tmp_path):
    source = tmp_path / "unpack.cu"
    source.write_text("""struct Block { float d; unsigned int scale[3]; };
extern "C" __global__ void unpack(const float *input, float *out) {
    const Block *blocks = (const Block *)input;
    out[0] = blocks[1].d;
}
""")
    _fresh(
        """
        import sys
        from crosstl import translate

        code = translate(sys.argv[1], backend="metal", format_output=False)
        assert "reinterpret_cast<const device Block*>(input)" in code
        assert "out[0] = blocks[1].d;" in code
        assert "crosstl.backend.Metal.MetalParser" not in sys.modules
        assert "crosstl.backend.Metal.MetalCrossGLCodeGen" not in sys.modules

        from crosstl.backend import metal_type_layout
        from crosstl.backend.Metal import type_layout
        for name in ("metal_operand_layout", "metal_type_layout", "metal_type_size"):
            assert getattr(type_layout, name) is getattr(metal_type_layout, name)
        assert type_layout.metal_type_layout("float3") == (16, 16)
        assert type_layout.metal_type_size("packed_float3") == 12
        """,
        source,
    )


def test_first_translation_preserves_depth_bias_and_gather_channel(tmp_path):
    source = tmp_path / "compare.cgl"
    source.write_text("""shader Compare {
            fragment {
                uniform texture2D depth;
                uniform comparison_sampler cmp;
                vec4 main(vec4 position @ gl_FragCoord) @ gl_FragColor {
                    float value = textureCompare(depth, cmp, position.xy, 0.5, 1.0);
                    return value + textureGatherCompare(depth, cmp, position.xy, 0.5, 1);
                }
            }
        }""")
    for target in ("directx", "mojo"):
        _fresh(
            """
            import sys
            from crosstl import translate
            from crosstl.translator.semantics.texture_operands import (
                COMPARE_BIAS, GATHER_COMPARE_COMPONENT, texture_operand_targets,
            )

            assert "crosstl.translator.codegen.directx_codegen" not in sys.modules
            assert "crosstl.translator.codegen.mojo_codegen" not in sys.modules
            assert "crosstl.translator.codegen.mojo_texture_runtime" not in sys.modules
            for feature in (COMPARE_BIAS, GATHER_COMPARE_COMPONENT):
                targets = texture_operand_targets(feature)
                assert {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "mojo"} <= targets
                assert ("wgsl" in targets) == (feature == COMPARE_BIAS)

            emitted = translate(sys.argv[1], backend=sys.argv[2], format_output=False)
            if sys.argv[2] == "directx":
                assert "depth.SampleCmpBias(cmp, position.xy, 0.5, 1.0)" in emitted
                assert "depth.GatherCmpGreen(cmp, position.xy, 0.5)" in emitted
            else:
                assert "_crossgl_sample[True]" in emitted and "bias, depth)[0]" in emitted
                assert "_crossgl_gather[True]" in emitted and "component, depth)" in emitted
                fragment = emitted.split("def fragment_main(", 1)[1]
                assert "0.5, 1.0)" in fragment and "0.5, 1)" in fragment
            """,
            source,
            target,
        )


def test_external_plugins_and_bundled_frontend_specs(tmp_path):
    # An external package can create a module in __init__ rather than on disk.
    external = tmp_path / "Example"
    external.mkdir()
    (external / "__init__.py").write_text(
        "import sys, types\n"
        "from crosstl.translator import BackendSpec\n"
        "spec = types.ModuleType(__name__ + '.backend_spec')\n"
        "spec.BACKEND_SPEC = BackendSpec('example', dict)\n"
        "sys.modules[spec.__name__] = spec\n"
    )
    frontend = tmp_path / "Rust"
    frontend.mkdir()
    (frontend / "__init__.py").write_text("")
    package = frontend / "source_spec"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from crosstl.translator import SourceSpec\n"
        "SOURCE_SPEC = SourceSpec('custom', ('.custom',), lambda: (str, str))\n"
    )
    _fresh(
        """
        import sys
        import crosstl.backend
        from crosstl.translator import codegen, plugin_loader, SOURCE_REGISTRY
        crosstl.backend.__path__ = [sys.argv[1], *crosstl.backend.__path__]
        plugin_loader._backend_root = lambda: sys.argv[1]
        plugin_loader.discover_backend_plugins()
        assert codegen.get_backend("example").codegen_class is dict
        assert SOURCE_REGISTRY.get("custom").load_lexer_parser() == (str, str)
        """,
        tmp_path,
    )
