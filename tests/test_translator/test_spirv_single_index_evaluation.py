"""SPIR-V evaluates a side-effecting subscript index once.

C, GLSL, HLSL and MSL evaluate each operand once, so ``float a = t[k--]`` decrements ``k`` once. The
SPIR-V emitter used to look at a declaration's initializer as a possible resource alias before
lowering it as a value, and to read an assignment's target back after storing through it; each
visit lowered the index again and repeated its side effect.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SHADER = """shader P {
    struct S { float x; float y; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        float t[4];
        int k;
        int next() { return k++; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            k = 0;
            t[0] = 1.0; t[1] = 2.0; t[2] = 3.0; t[3] = 4.0;
            BODY
        }
    }
}
"""

SIDE_EFFECT_CASES = {
    "scalar declaration": "float a = t[k--]; outp[i] = a;",
    "pre-increment declaration": "float a = t[++k]; outp[i] = a;",
    "integer declaration": "int u[4]; u[0] = 0; int a = u[k++]; outp[i] = float(a);",
    "vector declaration": (
        "vec2 w[2]; w[0] = vec2(1.0); vec2 a = w[k++]; outp[i] = a.x;"
    ),
    "struct declaration": "S s[2]; s[0].x = 1.0; S q = s[k++]; outp[i] = q.x;",
    "member declaration": "S s[2]; s[0].x = 1.0; float a = s[k++].x; outp[i] = a;",
    "vector component declaration": (
        "vec4 v = vec4(1.0); float a = v[k++]; outp[i] = a;"
    ),
    "storage buffer declaration": "float a = outp[k++]; outp[i] = a;",
    "call index declaration": "float a = t[next()]; outp[i] = a;",
    "assignment index declaration": "int j; float a = t[(j = k + 1)]; outp[i] = a;",
    "nested index declaration": "int u[4]; u[0] = 1; float a = t[u[k++]]; outp[i] = a;",
    "for initializer": "for (float a = t[k++]; a < 0.0; a += 1.0) { } outp[i] = 1.0;",
    "assignment value": "float a = (t[k++] = 2.0); outp[i] = a;",
    "vector member": "vec2 w[2]; w[0] = vec2(1.0); outp[i] = w[k++].y;",
    "vector swizzle": "vec2 w[2]; w[0] = vec2(1.0); vec2 a = w[k++].yx; outp[i] = a.x;",
    "component of a sum": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = (w[k++] + vec2(1.0)).y;"
    ),
    "component of a difference": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = (w[next()] - vec2(1.0)).x;"
    ),
    "subscript of a sum": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = (vec2(1.0) + w[k++])[1];"
    ),
    "nested swizzle": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = (w[k++].yx + vec2(1.0)).x;"
    ),
    "conditional operand": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = ((true ? w[k++] : w[0]) + w[0]).x;"
    ),
    "swizzle assignment read": (
        "vec2 w[2]; vec2 a = (w[k++].yx = vec2(3.0, 4.0)); outp[i] = a.x;"
    ),
    "swizzle assignment call index": (
        "vec2 w[2]; outp[i] = (w[next()].xy = vec2(3.0, 4.0)).x;"
    ),
    "swizzle compound value": (
        "vec2 w[2]; w[0] = vec2(1.0); outp[i] = (w[k++].yx += vec2(2.0)).x;"
    ),
    "indexed assignment value": (
        "vec2 w[2]; float a = (w[k++] = vec2(3.0, 4.0))[1]; outp[i] = a;"
    ),
    "assignment value statement": "float a; a = (t[k--] = 2.0); outp[i] = a;",
}


def _spirv(tmp_path, body, source=SHADER):
    path = tmp_path / "index.cgl"
    path.write_text(source.replace("BODY", body))
    # Unformatted output keeps numeric ids whether or not SPIRV-Tools is installed.
    return crosstl.translate(str(path), backend="vulkan", format_output=False)


def _main_body(spirv):
    entry = re.search(r'OpEntryPoint GLCompute (%\S+) "main"', spirv).group(1)
    start = spirv.index(f"{entry} = OpFunction ")
    return spirv[start : spirv.index("OpFunctionEnd", start)]


def _id(spirv, name):
    return re.search(rf'OpName (%\S+) "{name}"\n', spirv).group(1)


def _stores_to(spirv, body, name):
    return len(re.findall(rf"OpStore {re.escape(_id(spirv, name))} ", body))


def _validate(tmp_path, spirv):
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        return
    assembly = tmp_path / "index.spvasm"
    binary = tmp_path / "index.spv"
    assembly.write_text(spirv)
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", str(assembly), "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    result = subprocess.run(
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "body", SIDE_EFFECT_CASES.values(), ids=list(SIDE_EFFECT_CASES)
)
def test_side_effecting_index_runs_once(tmp_path, body):
    spirv = _spirv(tmp_path, body)
    main = _main_body(spirv)
    # One store for `k = 0`, one for the single evaluation of the index.
    expected = 1 if "next()" in body or "j = k" in body else 2
    assert _stores_to(spirv, main, "k") == expected
    if "next()" in body:
        assert main.count("OpFunctionCall") == 1
    if "j = k" in body:
        assert _stores_to(spirv, main, "j") == 1
    _validate(tmp_path, spirv)


def test_declaration_reads_the_element_the_side_effect_selected(tmp_path):
    spirv = _spirv(tmp_path, "float a = t[k--]; outp[i] = a;")
    main = _main_body(spirv)
    k, t = (re.escape(_id(spirv, name)) for name in ("k", "t"))
    old_k = re.search(rf"(%\S+) = OpLoad \S+ {k}\n\s*%\S+ = OpISub \S+ \1 ", main)
    assert old_k is not None
    chains = re.findall(rf"(%\S+) = OpAccessChain \S+ {t} (%\S+)\n", main)
    # Every access chain the declaration builds indexes with the value `k` had before `--`.
    declaration_chains = [chain for chain, used in chains if used == old_k.group(1)]
    assert declaration_chains
    assert len(chains) == len(declaration_chains) + 4  # t[0] .. t[3] = ...
    assert any(
        re.search(rf"= OpLoad \S+ {re.escape(chain)}\n", main)
        for chain in declaration_chains
    )


def test_storage_buffer_declaration_indexes_with_one_value(tmp_path):
    spirv = _spirv(tmp_path, "float a = outp[k++]; outp[i] = a;")
    main = _main_body(spirv)
    k, outp = (re.escape(_id(spirv, name)) for name in ("k", "outp"))
    old_k = re.search(rf"(%\S+) = OpLoad \S+ {k}\n\s*%\S+ = OpIAdd \S+ \1 ", main)
    assert old_k is not None
    indices = re.findall(rf"OpAccessChain \S+ {outp} \S+ (%\S+)\n", main)
    # The declaration's chains all use the old `k`; the final store indexes with `i`.
    assert set(indices[:-1]) == {old_k.group(1)}
    assert indices[-1] != old_k.group(1)


@pytest.mark.parametrize(
    "body",
    [
        "float a = t[k]; outp[i] = a;",
        "float a = t[k + 1]; outp[i] = a;",
        "S s[2]; s[1].x = 1.0; float a = s[k].x; outp[i] = a;",
    ],
)
def test_pure_index_declarations_still_translate(tmp_path, body):
    spirv = _spirv(tmp_path, body)
    assert _stores_to(spirv, _main_body(spirv), "k") == 1
    _validate(tmp_path, spirv)


def test_swizzle_and_subscript_read_back_the_assigned_element(tmp_path):
    source = SHADER.replace(
        "BODY",
        """
        vec4 w[4];
        w[0] = vec4(1.0, 2.0, 3.0, 4.0);
        w[1] = vec4(5.0, 6.0, 7.0, 8.0);
        w[2] = vec4(9.0);
        w[3] = vec4(10.0);
        float x = (w[k++].yx += vec2(10.0, 20.0)).x;
        float y = (w[k++] = vec4(30.0, 40.0, 50.0, 60.0))[1];
        outp[0] = x; outp[1] = y; outp[2] = float(k);
        outp[3] = w[0].x; outp[4] = w[1].x; outp[5] = w[2].x;
        """,
    )
    (values,) = kernel_values(
        tmp_path, source, "vulkan", [("f", [-1.0] * 7)], 1, suffix=".cgl"
    )
    assert list(values) == [12.0, 40.0, 2.0, 21.0, 30.0, 9.0, -1.0]


def test_vector_buffer_reads_evaluate_the_index_call_and_increment_once(tmp_path):
    source = SHADER.replace(
        "buffer float* outp;", "buffer float* outp; buffer vec4* rows;"
    ).replace(
        "BODY",
        """
        vec2 first = rows[next()].yx;
        float second = rows[k++].y;
        outp[0] = first.x; outp[1] = first.y;
        outp[2] = second; outp[3] = float(k);
        """,
    )
    # Four distinct rows keep even a repeated read in bounds.
    rows = [1.0, 6.0, 3.0, 4.0, 5.0, 9.0, 7.0, 8.0] + [10.0] * 4 + [11.0] * 4
    result, unchanged = kernel_values(
        tmp_path, source, "vulkan", [("f", [-1.0] * 5), ("f", rows)], 1, suffix=".cgl"
    )
    assert list(result) == [6.0, 1.0, 9.0, 2.0, -1.0]
    assert list(unchanged) == rows


@pytest.mark.parametrize(
    "pointer",
    [
        "buffers[k++] + 1",
        "1 + buffers[k++]",
        "buffers[0] + k++ + 1",
        "offsets[k++] + buffers[0]",
        "buffers[0] - offsets[k++]",
    ],
)
def test_pointer_arithmetic_evaluates_descriptor_and_offset_once(tmp_path, pointer):
    source = SHADER.replace(
        "buffer float* outp;",
        "RWStructuredBuffer<float> buffers[2] @buffer(0); buffer int* offsets @buffer(1);",
    )
    spirv = _spirv(tmp_path, f"buffers[1][i] = ({pointer})[i];", source)
    assert _stores_to(spirv, _main_body(spirv), "k") == 2
    _validate(tmp_path, spirv)


def test_computed_vector_access_reads_each_operand_once(tmp_path):
    source = SHADER.replace(
        "buffer float* outp;", "buffer float* outp; buffer vec4* rows;"
    ).replace(
        "BODY",
        """
        outp[0] = (rows[k++] + vec4(1.0)).x;
        outp[1] = (vec4(2.0) + rows[next()])[1];
        vec2 pair = (rows[k++] - vec4(3.0)).zy;
        outp[2] = pair.x; outp[3] = pair.y;
        outp[4] = (*(rows + k++) + vec4(4.0)).w;
        outp[5] = (rows + k++)[0].x;
        outp[6] = float(k);
        """,
    )
    # Distinguish the row and component, keeping duplicate reads in bounds.
    rows = list(range(1, 41))
    result, unchanged = kernel_values(
        tmp_path, source, "vulkan", [("f", [-1.0] * 8), ("f", rows)], 1, suffix=".cgl"
    )
    assert list(result) == [2.0, 8.0, 8.0, 7.0, 20.0, 17.0, 5.0, -1.0]
    assert list(unchanged) == rows


NESTED = """shader main {
    struct Row { float v[3]; };
    compute {
        @ stage_entry
        void main0(StructuredBuffer<float> in_ @buffer(0), RWStructuredBuffer<float> out_ @buffer(1), uint i @gl_GlobalInvocationID) {
            Row r[2];
            for (int k = 0; k < 6; k++) { r[k / 3].v[k % 3] = in_[k]; }
            int n = 0;
            out_[0] = r[n++].v[n];
            n = 0;
            r[n++].v[n] = 3.0;
            out_[1] = r[0].v[1];
            n = 0;
            out_[2] = r[n].v[n++];
            n = 0;
            out_[3] = r[n++].v[n++];
            float t[2][2][2];
            for (int k = 0; k < 8; k++) { t[k / 4][(k / 2) % 2][k % 2] = in_[k]; }
            n = 0;
            float x = t[n++][n--][n];
            out_[4] = x;
        }
    }
}
"""


def test_subscripts_of_one_access_are_evaluated_from_left_to_right(tmp_path):
    buffers = [("f", [5, 6, 7, 8, 9, 10, 11, 12]), ("f", [0] * 5)]
    values = kernel_values(tmp_path, NESTED, "vulkan", buffers, 1, suffix=".cgl")

    assert values[1] == [6, 3, 5, 3, 7]
