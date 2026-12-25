"""OpenGL project translation proves 64-bit buffer indices from the source, its metadata contracts and its dispatch.

GLSL has no 64-bit subscripts, so an index is narrowed only where its range is proven. Each kernel here has a
proof that needs one step of the analysis: a shifted coordinate, a loop that never runs, a helper's return value, an
offset held in a structure or in a pointer array, or a loop guard that excludes a tail iteration.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.dispatch_regions import plan_dispatch_regions
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def diagnostics(tmp_path, source, entry, *, exact=(), workgroup=(1, 1, 1), grid=None):
    """The messages of an OpenGL translation; its output is compiled when there are none."""
    (tmp_path / "kernel.metal").write_text(HEADER + source)
    options = {"preserve_resource_origins": True}
    if grid is not None:
        region = plan_dispatch_regions(grid, workgroup)[0].to_json()
        options["target_options"] = {"opengl": {"dispatch_region": region}}
    report = translate_project(
        ProjectConfig(
            root=tmp_path.resolve(),
            source_roots=(".",),
            include_patterns=("kernel.metal",),
            targets=("opengl",),
            output_dir="out",
            entry_points={"kernel.metal": (entry,)},
            workgroup_size=workgroup,
            metadata_preconditions=[
                dict(source="kernel.metal", entryPoint=entry, **item) for item in exact
            ],
            source_options={"metal": options},
        ),
        format_output=False,
    ).to_json()
    messages = [item["message"] for item in report["diagnostics"]]
    if not messages:
        (artifact,) = (tmp_path / "out").rglob("*.glsl")
        compile_glsl(artifact.read_text(), tmp_path)
    return messages


def compile_glsl(code, tmp_path):
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "shader.comp"
        shader.write_text(code)
        result = subprocess.run(
            [validator, "-G", str(shader), "-o", str(tmp_path / "shader.out")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + code


def value(parameter, low, high=None, **where):
    return dict(
        parameter=parameter, minimum=low, maximum=low if high is None else high, **where
    )


@pytest.mark.parametrize("bound", ["0", "int(offset % 4ul)", "int(offset % 3ul)"])
def test_loops_that_never_run_or_run_once(tmp_path, bound):
    source = f"""
kernel void read_value(const device uint* values [[buffer(0)]], constant ulong& index [[buffer(1)]],
                       constant ulong& offset [[buffer(2)]], device uint* result [[buffer(3)]]) {{
    values += index;
    for (int i = 0; i < {bound}; ++i) {{ result[0] = values[ulong(i)]; }}
    result[1] = 7;
}}
"""
    exact = [value("index", 0, 3), value("offset", 16)]
    assert diagnostics(tmp_path, source, "read_value", exact=exact) == []


SHIFT = """
kernel void checked(device uint* destination [[buffer(0)]], constant ulong& stride [[buffer(1)]],
                    uint3 index [[thread_position_in_grid]]) {{ {body} }}
"""


@pytest.mark.parametrize(
    "body",
    [
        "destination[ulong(index.x) * stride + (ulong(index.y) << 2)] = 7;",
        "destination += ulong(index.x) * stride; destination[ulong(index.y) << 2] = 7;",
        "destination += ulong(index.x) * stride; ulong at = ulong(index.y) << 2; destination[at] = 7;",
        "destination[(ulong(index.x) * stride) >> 1] = 7;",
    ],
)
def test_shifted_coordinates(tmp_path, body):
    source = SHIFT.format(body=body)
    exact = [value("stride", 16)]
    assert diagnostics(tmp_path, source, "checked", exact=exact, grid=(3, 2, 1)) == []


def test_a_shift_past_the_target_range_is_refused(tmp_path):
    source = SHIFT.format(body="destination[ulong(index.y) << 63] = 7;")
    (message,) = diagnostics(
        tmp_path, source, "checked", exact=[value("stride", 16)], grid=(3, 2, 1)
    )
    assert "index range out of target range" in message


@pytest.mark.parametrize("stride, base", [(3, 2), (-2, 7)])
def test_the_return_value_of_a_scalar_helper(tmp_path, stride, base):
    source = """
int source_offset(uint lane, constant long& stride) { return lane * int(stride); }
kernel void checked_offset(constant long& stride [[buffer(0)]], constant long& base [[buffer(1)]],
                           const device int* values [[buffer(2)]], device int* results [[buffer(3)]],
                           uint lane [[thread_position_in_grid]]) {
    if (lane < 4) results[lane] = values[base + source_offset(lane, stride)];
}
"""
    exact = [value("stride", stride), value("base", base)]
    assert (
        diagnostics(
            tmp_path, source, "checked_offset", exact=exact, workgroup=(4, 1, 1)
        )
        == []
    )


@pytest.mark.parametrize("record", [0, 1])
def test_an_offset_held_in_a_structure(tmp_path, record):
    source = f"""
struct Params {{ uint bias; uint scale; }};
struct Cursor {{ constant Params* row; }};
uint sum(Cursor c) {{ return c.row[0].bias + c.row[0].scale; }}
kernel void parameters(constant Params* params [[buffer(0)]], device uint* results [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {{
    Cursor cursor{{params + {record}}};
    uint value = sum(cursor);
    results[4u + (tid & 3u)] = value + tid;
}}
"""
    assert diagnostics(tmp_path, source, "parameters") == []


@pytest.mark.parametrize(
    "pointer", ["view.data", "view.data + (tid & 3u)", "(tid & 3u) + view.data"]
)
def test_generated_load_helpers_take_one_index_type(tmp_path, pointer):
    source = f"""
struct View {{ const constant int* data; }};
int read_value(const constant int* values) {{ return values[0]; }}
kernel void load_view(const constant int* values [[buffer(0)]], device int* results [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {{
    View view{{values}};
    results[tid & 3u] = read_value({pointer});
}}
"""
    assert diagnostics(tmp_path, source, "load_view") == []


ARRAY = """
long get_offset(const constant long& base) {{ return base; }}
void read_value(thread uint total[1], const device uint* values[1]) {{ {update} total[0] = values[0][0]; }}
kernel void bounded_view(const device uint* input [[buffer(0)]], const constant long& base [[buffer(1)]],
                         device uint* results [[buffer(2)]]) {{
    const device uint* row = input + get_offset(base);
    uint total = 0;
    read_value(&total, &row);
    results[0] = total;
}}
"""


@pytest.mark.parametrize(
    "update, proven",
    [
        ("", True),
        ("values[0] += 1;", True),
        ("values[0] += 2147483647;", False),
        ("values[0] -= 4;", False),
    ],
)
def test_an_offset_held_in_a_pointer_array(tmp_path, update, proven):
    messages = diagnostics(
        tmp_path,
        ARRAY.format(update=update),
        "bounded_view",
        exact=[value("base", 0, 3)],
    )
    if proven:
        assert messages == []
    else:
        assert "composed pointer index range unproven" in messages[0]


def test_pointers_that_advance_from_the_previous_element(tmp_path):
    source = """
kernel void read_value(const device uint* values [[buffer(0)]], constant long& stride [[buffer(1)]],
                       device uint* results [[buffer(2)]]) {
    const device uint* rows[4];
    rows[0] = values;
    for (int i = 1; i < 4; ++i) { rows[i] = rows[i - 1] + stride; }
    results[0] = rows[3][0];
}
"""
    exact = [value("stride", 0, 3)]
    assert diagnostics(tmp_path, source, "read_value", exact=exact) == []


@pytest.mark.parametrize("base, proven", [(2, True), (1, False)])
def test_a_loop_guard_excludes_the_tail_of_a_reversed_layout(tmp_path, base, proven):
    # Without the guard x + i < width the last element of the row x = 2 would be read below the first one.
    source = """
kernel void copy(const constant int* shape [[buffer(0)]], const constant long* a [[buffer(1)]],
                 const constant long* b [[buffer(2)]], const constant long& src_base [[buffer(3)]],
                 const constant long& dst_base [[buffer(4)]], const device int* src [[buffer(5)]],
                 device int* dst [[buffer(6)]], uint3 grid [[thread_position_in_grid]]) {
    int x = 2 * int(grid.x);
    int2 at = int2(x * int(a[1]) + int(grid.y) * int(a[0]), x * int(b[1]) + int(grid.y) * int(b[0]));
    int src_step = int(a[1]);
    int dst_step = int(b[1]);
    int width = shape[1];
    for (int i = 0; i < 2 && x + i < width; ++i) {
        dst[dst_base + at.y] = src[src_base + at.x];
        at.x += src_step;
        at.y += dst_step;
    }
}
"""
    exact = [
        value("src_base", base),
        value("dst_base", 0),
        *(
            value(name, item, element=element)
            for name, items in {"shape": (2, 3), "a": (3, -1), "b": (1, 2)}.items()
            for element, item in enumerate(items)
        ),
    ]
    messages = diagnostics(tmp_path, source, "copy", exact=exact, grid=(2, 2, 1))
    if proven:
        assert messages == []
    else:
        assert "index range may be negative" in messages[0]


def test_a_tail_loop_guarded_by_its_index(tmp_path):
    source = """
kernel void copy(const constant int& size [[buffer(0)]], const device int* src [[buffer(1)]],
                 device int* dst [[buffer(2)]], uint3 index [[thread_position_in_grid]],
                 uint3 grid [[threads_per_grid]]) {
    long offset = 2 * (index.x + grid.x * long(index.y));
    if (offset + 2 > size) {
        for (int i = 0; offset + i < size; ++i) dst[offset + i] = src[offset + i];
    } else {
        for (int i = 0; i < 2; ++i) dst[offset + i] = src[offset + i];
    }
}
"""
    exact = [value("size", 23)]
    assert diagnostics(tmp_path, source, "copy", exact=exact, grid=(3, 4, 1)) == []


@pytest.mark.parametrize(
    "start, reason",
    [
        ("2147483646ul", None),
        ("2147483647ul", "constant index out of range"),
        ("4294967296ul", "constant index out of range"),
        ("source_offset", "index range unproven"),
    ],
)
def test_every_word_of_a_record_copy_is_addressable(tmp_path, start, reason):
    source = f"""
struct alignas(sizeof(float)) ByteBlock {{ uchar bytes[sizeof(float) * 2]; }};
kernel void copy_values(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
                        constant ulong& source_offset [[buffer(2)]]) {{
    threadgroup float shared[2];
    *((threadgroup ByteBlock*)(&shared[0])) = *((const device ByteBlock*)(&input[{start}]));
    output[0] = shared[0];
    output[1] = shared[1];
}}
"""
    messages = diagnostics(tmp_path, source, "copy_values")
    if reason is None:
        assert messages == []
    else:
        assert reason in messages[0]


@pytest.mark.parametrize(
    "body",
    [
        "return sharedValues[group * 4u + 3u];",
        "return lid.x < groups ? sharedValues[lid.x * 4u + 3u] : 0.0;",
        "if (lid.x < groups) { return sharedValues[lid.x * 4u + 3u]; } return 0.0;",
    ],
)
def test_subgroup_ranges_reach_workgroup_pointer_helpers(tmp_path, body):
    source = f"""
shader Bounds {{
    RWStructuredBuffer<float> output @register(u0);
    float read_shared(threadgroup float* sharedValues, uint3 lid, uint group, uint groups) {{ {body} }}
    compute {{
        @numthreads(128, 1, 1)
        void main(uint3 lid @gl_LocalInvocationID, uint group @gl_SubgroupID, uint groups @gl_NumSubgroups) {{
            threadgroup float values[128];
            values[lid.x] = float(lid.x);
            memoryBarrierShared();
            barrier();
            float result = read_shared(values, lid, group, groups);
            output[lid.x] = WaveActiveSum(result);
        }}
    }}
}}
"""
    program = Parser(Lexer(source).tokens).parse()
    code = GLSLCodeGen(software_subgroup_width=32).generate_stage(program, "compute")
    compile_glsl(code, tmp_path)


@pytest.mark.parametrize(
    "backend", ["opengl", "metal", "cuda", "hip", "wgsl", "directx", "slang", "mojo"]
)
def test_leading_type_arguments_are_not_passed_as_values(tmp_path, backend):
    path = tmp_path / "bump.cgl"
    path.write_text("""
shader main {
    buffer float* results;
    void bump<T>(inout T value, T step) { value = value + step; }
    compute {
        @numthreads(1, 1, 1)
        void main() { vec2 w = vec2(1.0); bump(vec2, w, w); results[0] = w.x; }
    }
}
""")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "(vec2, " not in code
    assert "bump_vec2" in code
