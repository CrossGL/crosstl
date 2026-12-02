"""Shader clocks and the sample mask in the rust-gpu output.

The GLSL shader clock built-ins call ``spirv_std::arch::read_clock_khr`` and ``read_clock_uvec2_khr``
(:mod:`crosstl.translator.codegen.rust_gpu_shader_clock`); ``gl_SampleMaskIn``, ``gl_SampleMask`` and HLSL's
``SV_Coverage`` are ``#[spirv(sample_mask)]`` entry parameters of type ``[u32; N]``, whose element 0 is a CrossGL
scalar (:mod:`crosstl.translator.codegen.rust_gpu_stage_io`). Each crate compiles with rust-gpu for Vulkan 1.1, as
the coverage harness compiles Rust probes, when rust-gpu is available.
"""

from __future__ import annotations

import subprocess

import pytest

from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tools.coverage import rustgpu

from .test_codegen.test_rust_codegen import generate_code, parse_code, tokenize_code


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _assert_compiles(code, tmp_path):
    """Link ``code`` as a rust-gpu shader crate, which validates the SPIR-V module rust-gpu writes."""
    command = rustgpu.command(rustgpu.TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    (tmp_path / "generated.rs").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + code


def _subgroup(function):
    return f"spirv_std::arch::{function}::<{{ spirv_std::memory::Scope::Subgroup as u32 }}>()"


def _device(function):
    return f"spirv_std::arch::{function}::<{{ spirv_std::memory::Scope::Device as u32 }}>()"


def test_shader_clocks_read_the_spirv_std_counters(tmp_path):
    code = _rust("""
    shader Clock {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer uint64_t* out_buf;
            buffer uvec2* pair_buf;
            void main() {
                out_buf[0] = clockARB() + clockRealtimeEXT();
                pair_buf[0] = clock2x32ARB() + clockRealtime2x32EXT();
            }
        }
    }
    """)
    # GL_ARB_shader_clock reads at Subgroup scope and GL_EXT_shader_realtime_clock at Device scope, as glslang does.
    assert _subgroup("read_clock_khr") in code
    assert _device("read_clock_khr") in code
    assert _subgroup("read_clock_uvec2_khr") in code
    assert _device("read_clock_uvec2_khr") in code
    assert "clockARB" not in code and "clock2x32ARB" not in code
    _assert_compiles(code, tmp_path)


def test_a_shader_clock_with_operands_is_refused():
    with pytest.raises(RustLoweringRefused) as refused:
        _rust("""
        shader Clock {
            compute {
                layout(local_size_x = 1) in;
                buffer uint64_t* out_buf;
                void main() { out_buf[0] = clockARB(1u); }
            }
        }
        """)
    assert "shader clock builtin" in str(refused.value)
    assert "'clockARB' takes no operands" in str(refused.value)


def test_sample_mask_output_member_is_a_word_array(tmp_path):
    code = _rust("""
    shader Probe {
        struct FragmentInput { vec2 uv; };
        struct FragmentOutput { vec4 color; uint mask @ gl_SampleMask; };
        fragment {
            FragmentOutput main(FragmentInput input) {
                FragmentOutput output;
                output.color = vec4(input.uv, 0.0, 1.0);
                output.mask = 1u;
                return output;
            }
        }
    }
    """)
    assert "#[spirv(sample_mask)] out_mask: &mut [u32; 1]" in code
    assert "*out_mask = [return_value.mask];" in code
    _assert_compiles(code, tmp_path)


def test_sample_mask_input_member_reads_word_zero(tmp_path):
    code = _rust("""
    shader Probe {
        struct FragmentInput { vec2 uv; uint mask @ gl_SampleMaskIn; };
        struct FragmentOutput { vec4 color; };
        fragment {
            FragmentOutput main(FragmentInput input) {
                FragmentOutput output;
                output.color = vec4(input.uv, float(input.mask & 1u), 1.0);
                return output;
            }
        }
    }
    """)
    assert "#[spirv(sample_mask, flat)] input_mask: [u32; 1]" in code
    assert "mask: (input_mask[0])" in code
    _assert_compiles(code, tmp_path)


def test_sv_coverage_parameter_and_result(tmp_path):
    code = _rust("""
    shader Probe {
        struct PSOut { vec4 color @ SV_Target0; uint mask @ SV_Coverage; };
        fragment {
            PSOut main(vec2 uv @ TEXCOORD0, uint coverage @ SV_Coverage) {
                PSOut o;
                o.color = vec4(uv, 0.0, 1.0);
                o.mask = coverage & 3u;
                return o;
            }
        }
    }
    """)
    assert "#[spirv(sample_mask, flat)] coverage_in: [u32; 1]" in code
    assert "let coverage: u32 = (coverage_in[0]);" in code
    assert "#[spirv(sample_mask)] out_mask: &mut [u32; 1]" in code
    _assert_compiles(code, tmp_path)


def test_signed_sample_mask_arrays_keep_their_bits(tmp_path):
    """GLSL declares the masks ``int[]``; each word converts with ``as``, which keeps its bits."""
    output = _rust("""
    shader Probe {
        struct FragmentOutput { vec4 color; int mask[1] @ gl_SampleMask; };
        fragment {
            FragmentOutput main(vec2 uv) {
                FragmentOutput output;
                output.color = vec4(uv, 0.0, 1.0);
                output.mask[0] = -1;
                return output;
            }
        }
    }
    """)
    assert "*out_mask = [return_value.mask[0] as u32];" in output
    (tmp_path / "output").mkdir()
    _assert_compiles(output, tmp_path / "output")

    source = _rust("""
    shader Probe {
        struct FragmentInput { vec2 uv; int mask[1] @ gl_SampleMaskIn; };
        fragment {
            vec4 main(FragmentInput input) @ gl_FragColor {
                return vec4(input.uv, float(input.mask[0] & 1), 1.0);
            }
        }
    }
    """)
    assert "mask: [input_mask[0] as i32]" in source
    (tmp_path / "input").mkdir()
    _assert_compiles(source, tmp_path / "input")


def test_a_floating_point_sample_mask_is_refused():
    with pytest.raises(RustLoweringRefused) as refused:
        _rust("""
        shader Probe {
            struct FragmentOutput { vec4 color; float mask @ gl_SampleMask; };
            fragment {
                FragmentOutput main(vec2 uv) {
                    FragmentOutput output;
                    output.color = vec4(uv, 0.0, 1.0);
                    output.mask = 1.0;
                    return output;
                }
            }
        }
        """)
    assert "built-in gl_SampleMask is declared float" in str(refused.value)
