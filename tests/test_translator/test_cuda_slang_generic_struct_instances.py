"""CUDA and Slang output of CrossGL generic structs (issue #4002).

Both generators declared ``struct Box<T> { T x; };`` as ``struct Box { T x; };`` and still wrote each use as
``Box<float>``: clang's CUDA syntax check reported ``unknown type name 'T'`` and slangc ``undefined identifier``. Like
HIP, Metal, HLSL and GLSL output, they now declare one struct per instance, ``struct Box_float { float x; };``, name
the instance by it, and drop the generic definition. Each struct is declared after the structs its members name.
"""

import re

import pytest

import crosstl

BACKENDS = ["cuda", "slang"]

ISSUE_PROGRAM = """
shader main {
    struct Box<T> { T x; };
    buffer float* results;
    T get<T>(Box<T> b) { return b.x; }
    compute {
    @ numthreads(1, 1, 1)
    void main() { Box<float> b; b.x = 1.0; results[0] = get<float>(b); }
    }
}
"""

ARRAY_MEMBER_PROGRAM = """
shader main {
    struct Pair<T> { T v[2]; };
    buffer float* results;
    compute {
    @ numthreads(1, 1, 1)
    void main() { Pair<float> p; p.v[1] = results[1]; results[0] = p.v[1]; }
    }
}
"""

# ``Holder`` names instances before ``Box`` is declared, and ``Box<Light>`` names a struct declared after ``Box``.
ORDER_PROGRAM = """
shader main {
    struct Holder { Box<Light> inner; Box<vec2> pos[2]; };
    generic<T> struct Box { T value; }
    struct Light { vec3 color; float power; };
    generic<T> struct Unused { T u; }
    buffer float* results;
    compute {
    @ numthreads(1, 1, 1)
    void main() {
        Holder h;
        h.inner.value.power = results[1];
        Box<float> boxes[3];
        boxes[2].value = h.inner.value.power;
        results[0] = boxes[2].value;
    }
    }
}
"""

NESTED_PROGRAM = """
shader main {
    generic<T> struct Box { T value; }
    generic<T, N> struct Ring { T items[N]; int head; }
    buffer float* results;
    compute {
    @ numthreads(1, 1, 1)
    void main() {
        Box<Box<int>> nested;
        nested.value.value = 2;
        Ring<float, 4> r;
        r.items[3] = results[1];
        results[0] = r.items[3] + float(nested.value.value);
    }
    }
}
"""

CONSTRUCTOR_PROGRAM = """
shader main {
    generic<T, U> struct Pair { T first; U second; }
    buffer float* results;
    compute {
    @ numthreads(1, 1, 1)
    void main() {
        Pair<vec2, float> p = Pair<vec2, float>(vec2(results[1]), 2.0);
        Pair<int, float> q = Pair<int, float>(3, results[2]);
        results[0] = p.first.x + p.second + float(q.first) + q.second;
    }
    }
}
"""

PLAIN_PROGRAM = """
shader main {
    struct Light { vec3 color; float power; };
    struct Scene { Light lights[2]; int count; };
    buffer float* results;
    compute {
    @ numthreads(1, 1, 1)
    void main() { Scene s; s.lights[1].power = results[1]; results[0] = s.lights[1].power; }
    }
}
"""


def _translate(tmp_path, backend, source):
    path = tmp_path / "generic_structs.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _struct_declarations(code):
    """The struct declarations from ``code``, by name, in the order they are written, with CUDA's braces as Slang's."""
    code = code.replace(" {\n", "\n{\n")
    return {
        match.group(1): match.group(0)
        for match in re.finditer(r"^struct (\w+)\n\{\n.*?^\};", code, re.M | re.S)
    }


def _user_structs(code, names):
    """The names among ``names`` that ``code`` declares, in declaration order."""
    return [name for name in _struct_declarations(code) if name in names]


def _struct(*lines):
    name, *members = lines
    body = "".join(f"    {member}\n" for member in members)
    return f"struct {name}\n{{\n{body}}};"


@pytest.mark.parametrize("backend", BACKENDS)
def test_issue_program_declares_a_struct_per_instance(tmp_path, backend):
    output = _translate(tmp_path, backend, ISSUE_PROGRAM)

    assert _struct_declarations(output)["Box_float"] == _struct("Box_float", "float x;")
    assert re.findall(r"^struct Box\b.*$", output, re.M) == []
    assert re.findall(r"\bBox<", output) == []
    assert (
        re.findall(r"^.*\bget_float\(.*$", output, re.M)[0]
        == {
            "cuda": "__device__ float get_float(Box_float b) {",
            "slang": "float get_float(Box_float b)",
        }[backend]
    )
    assert re.findall(r"^\s*Box_float b;$", output, re.M) == ["    Box_float b;"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_array_member_instances_keep_the_array(tmp_path, backend):
    output = _translate(tmp_path, backend, ARRAY_MEMBER_PROGRAM)

    assert _struct_declarations(output)["Pair_float"] == _struct(
        "Pair_float", "float v[2];"
    )
    assert re.findall(r"^\s*Pair_float p;$", output, re.M) == ["    Pair_float p;"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_structs_follow_the_structs_their_members_name(tmp_path, backend):
    output = _translate(tmp_path, backend, ORDER_PROGRAM)
    declarations = _struct_declarations(output)
    names = {"Holder", "Light", "Box_Light", "Box_vec2", "Box_float", "Unused"}

    assert _user_structs(output, names) == [
        "Light",
        "Box_Light",
        "Box_vec2",
        "Holder",
        "Box_float",
    ]
    assert declarations["Box_Light"] == _struct("Box_Light", "Light value;")
    assert declarations["Box_vec2"] == _struct("Box_vec2", "float2 value;")
    assert declarations["Holder"] == _struct(
        "Holder", "Box_Light inner;", "Box_vec2 pos[2];"
    )
    assert re.findall(r"^\s*Box_float boxes\[3\];$", output, re.M) == [
        "    Box_float boxes[3];"
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_nested_instances_and_value_parameters(tmp_path, backend):
    output = _translate(tmp_path, backend, NESTED_PROGRAM)
    declarations = _struct_declarations(output)

    assert _user_structs(output, {"Box_int", "Box_Box_int", "Ring_float_4"}) == [
        "Box_int",
        "Box_Box_int",
        "Ring_float_4",
    ]
    assert declarations["Box_Box_int"] == _struct("Box_Box_int", "Box_int value;")
    assert declarations["Ring_float_4"] == _struct(
        "Ring_float_4", "float items[4];", "int head;"
    )


@pytest.mark.parametrize(
    ("backend", "lines"),
    [
        (
            "cuda",
            [
                "    Pair_vec2_float p = Pair_vec2_float{make_float2(results[1], results[1]), 2.0f};",
                "    Pair_int_float q = Pair_int_float{3, results[2]};",
            ],
        ),
        (
            "slang",
            [
                "    Pair_vec2_float p = Pair_vec2_float(float2(results[1]), 2.0);",
                "    Pair_int_float q = Pair_int_float(3, results[2]);",
            ],
        ),
    ],
)
def test_constructors_name_the_instance(tmp_path, backend, lines):
    output = _translate(tmp_path, backend, CONSTRUCTOR_PROGRAM)

    assert re.findall(r"^\s*Pair_\w+ [pq] = .*$", output, re.M) == lines


@pytest.mark.parametrize("backend", BACKENDS)
def test_programs_without_generic_structs_keep_their_declarations(tmp_path, backend):
    output = _translate(tmp_path, backend, PLAIN_PROGRAM)
    declarations = _struct_declarations(output)

    assert _user_structs(output, {"Light", "Scene"}) == ["Light", "Scene"]
    assert declarations["Light"] == _struct("Light", "float3 color;", "float power;")
    assert declarations["Scene"] == _struct("Scene", "Light lights[2];", "int count;")
