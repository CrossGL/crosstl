"""Wide 16-bit workgroup arrays fit on OpenGL and preserve the bits of both lanes."""

import re

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator.refusals import OpenGLRefusal
from tests.kernel_value_helpers import run_code

# Consecutive invocations store adjacent lanes of each word. A reader held in a
# record makes the compiler move the tile to a global and synthesize accessors.
HEADER = """#include <metal_stdlib>
using namespace metal;
"""
READER = """struct Reader {
    const threadgroup bfloat* src;
    bfloat read(uint offset) const { return src[offset]; }
};
"""
KERNEL = """kernel void reverse_tile(const device bfloat* values [[buffer(0)]],
                         device bfloat* results [[buffer(1)]],
                         uint lid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat tile[12288];
    for (uint i = lid; i < 12288u; i += 256u) {
        tile[i] = values[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Reader reader{tile};
    for (uint i = lid; i < 12288u; i += 256u) {
        results[i] = reader.read(12287u - i);
    }
}
"""
SOURCE = HEADER + READER + KERNEL
LOCAL = HEADER + KERNEL.replace("bfloat", "half").replace(
    "Reader reader{tile};", ""
).replace("reader.read(12287u - i)", "tile[12287u - i]")


def _translate(tmp_path, source):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=(path.name,),
        output_dir="out",
        targets=("opengl",),
        workgroup_size=(256, 1, 1),
    )
    report = translate_project(config, format_output=False).to_json()
    assert not report["diagnostics"]
    (artifact,) = report["artifacts"]
    return (tmp_path / artifact["path"]).read_text()


@pytest.mark.parametrize("source", [SOURCE, LOCAL], ids=["aggregate", "local"])
def test_24_kib_tile_fits_and_uses_atomic_word_accesses(tmp_path, source):
    code = _translate(tmp_path, source)
    name = re.search(r"shared uint (\w+)\[6144\];", code)[1]
    assert f"atomicAnd({name}[" in code
    assert f"atomicOr({name}[" in code
    assert re.search(rf"atomicOr\({name}\[.*?\], 0u\)", code)


@pytest.mark.parametrize("source", [SOURCE, LOCAL], ids=["bfloat", "half"])
def test_adjacent_writers_preserve_narrow_payloads_and_guards(tmp_path, source):
    code = _translate(tmp_path, source)
    # Physical float32 carriers include both signs, subnormals and NaN payloads.
    if source == SOURCE:
        words = [
            x << 16 for x in (0, 1, 0x7F, 0x80, 0x3F80, 0x7F7F, 0x7F80, 0x7F81, 0x7FC2)
        ]
    else:
        words = [
            0,
            0x33800000,
            0x387FC000,
            0x38800000,
            0x3F800000,
            0x477FE000,
            0x7F800000,
            0x7F802000,
            0x7FC04000,
        ]
    words.extend(x | 0x80000000 for x in words[:])
    values = [words[i % len(words)] for i in range(12288)]
    guards = [0xDEADBEEF] * 4
    buffers = [("I", values + guards), ("I", [0xDEADBEEF] * len(values) + guards)]
    before, after = run_code(tmp_path, "glsl", code, buffers, 1)
    assert before == values + guards
    assert after == values[::-1] + guards


def _tile(size):
    return f"""shader Test {{
        compute {{
            layout(local_size_x = 64) in;
            buffer float* results;
            void main() {{
                uint i = gl_LocalInvocationIndex;
                threadgroup half[{size}] tile;
                tile[i] = half(float(i));
                tile[i] += tile[i];
                workgroupBarrier();
                results[i] = float(tile[63u - i]);
            }}
        }}
    }}"""


def _compile(tmp_path, source):
    path = tmp_path / "kernel.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="opengl", format_output=False)


def test_the_last_fitting_tile_is_unchanged(tmp_path):
    code = _compile(tmp_path, _tile(8192))
    assert re.search(r"shared float \w+\[8192\];", code)
    assert "atomic" not in code


def test_pack_an_odd_tile_without_clearing_before_a_compound_read(tmp_path):
    code = _compile(tmp_path, _tile(8193))
    assert re.search(r"shared uint \w+\[4097\];", code)
    (out,) = run_code(tmp_path, "glsl", code, [("f", [-1.0] * 64)], 1)
    assert out == [2.0 * i for i in reversed(range(64))]


def test_reject_excess_storage_before_pipeline_creation(tmp_path):
    with pytest.raises(OpenGLRefusal, match="32768 bytes"):
        _compile(tmp_path, _tile(16385))


def test_combined_tiles_over_the_limit_preserve_mixed_lanes(tmp_path):
    source = _tile(4097).replace(
        "tile[i] += tile[i];",
        """threadgroup bfloat16[4096] second;
                second[i] = bfloat16(tile[i] + 1.0);
                tile[i] += half(second[i]);""",
    )
    code = _compile(tmp_path, source)
    for words in (2049, 2048):
        assert re.search(rf"shared uint \w+\[{words}\];", code)
    (out,) = run_code(tmp_path, "glsl", code, [("f", [-1.0] * 64)], 1)
    assert out == [2.0 * i + 1.0 for i in reversed(range(64))]


def test_account_for_other_static_workgroup_storage(tmp_path):
    source = _tile(8192).replace(
        "tile[i] += tile[i];",
        """threadgroup float[1] extra;
                if (i == 0u) { extra[0] = float(tile[i]); }
                workgroupBarrier();
                tile[i] += half(extra[0]);""",
    )
    code = _compile(tmp_path, source)
    assert re.search(r"shared uint \w+\[4096\];", code)
    assert re.search(r"shared float \w+\[1\];", code)


def test_reject_an_unsafe_tile_instead_of_duplicating_a_read_index(tmp_path):
    source = _tile(8193).replace("tile[63u - i]", "tile[i++]")
    with pytest.raises(OpenGLRefusal, match="32768 bytes"):
        _compile(tmp_path, source)


@pytest.mark.parametrize("kind,step", [("half", 2**-10), ("bfloat16", 2**-7)])
def test_store_rounds_once_at_ties_and_evaluates_its_index_once(tmp_path, kind, step):
    source = (
        _tile(8193)
        .replace("half", kind)
        .replace(
            f"tile[i] = {kind}(float(i));",
            f"tile[i++] = {kind}(1.0 + float(gl_LocalInvocationIndex) * {step / 2});",
        )
        .replace("tile[i] += tile[i];", "i--;")
    )
    code = _compile(tmp_path, source)
    assert code.count("i++") == 1
    (out,) = run_code(tmp_path, "glsl", code, [("f", [-1.0] * 64)], 1)
    assert out == [1.0 + round(i / 2) * step for i in reversed(range(64))]


@pytest.mark.parametrize("kind", ["half", "f16", "float16_t", "bfloat16_t"])
def test_tile_aliases_with_constant_expressions_have_the_same_layout(tmp_path, kind):
    source = _tile("4096 * 3").replace("half", kind)
    code = _compile(tmp_path, source)
    assert re.search(r"shared uint \w+\[6144\];", code)
    (out,) = run_code(tmp_path, "glsl", code, [("f", [-1.0] * 64)], 1)
    assert out == [2.0 * i for i in reversed(range(64))]


@pytest.mark.parametrize("extent", ["0", "1 - 2"])
def test_proven_nonpositive_tile_extents_are_refused(tmp_path, extent):
    with pytest.raises(OpenGLRefusal, match="positive length"):
        _compile(tmp_path, _tile(extent))


def test_unknown_extent_keeps_its_symbol(tmp_path):
    source = _tile("COUNT").replace(
        "shader Test {", "shader Test { const int COUNT = 64;"
    )
    code = _compile(tmp_path, source)
    assert re.search(r"shared float \w+\[COUNT\];", code)
    assert "atomic" not in code


def test_constant_expression_cannot_exceed_the_packed_budget(tmp_path):
    with pytest.raises(OpenGLRefusal, match="32772 bytes"):
        _compile(tmp_path, _tile("2 * 8192 + 1"))
