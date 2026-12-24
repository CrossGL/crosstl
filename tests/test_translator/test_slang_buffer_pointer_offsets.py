"""Slang output keeps a pointer into one storage buffer as an element offset into it.

A Slang structured buffer has no address a ``T*`` could hold (Slang User's Guide, "Pointers (limited)"), so the
Slang generator refused every CrossGL pointer local and helper pointer parameter, also those that only ever point
into one ``buffer T* data``. ``codegen.slang_buffer_pointer_offsets`` keeps such a pointer as an ``int`` element
offset and indexes the buffer where the pointer is dereferenced (#3078).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused

LOCAL = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float* p = &outp[i];
            *p = fin[i] * 2.0;
            *p += *p * 4.0 + 1.0;
        }
    }
}
"""

ARITHMETIC = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float* p = outp + i;
            *p = fin[i];
            float* q = p - i;
            q[i] = *(q + i) * 4.0;
            q = q + i;
            *q += 1.0;
        }
    }
}
"""

# #3078: a helper's pointer parameter receives the buffer and a view of it.
HELPER = """shader Views {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        void store(float* p, uint i) { p[i] = 1.0; }
        void main() {
            float* p = data + 1;
            p[0] = 1.0;
            store(data, 0u);
            store(p, 2u);
        }
    }
}
"""

STRUCTS = """struct Particle { vec4 pos; float mass; };
shader Walk {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer Particle* parts;
        buffer float* other;
        uniform uint count;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Particle* p = &parts[i];
            Particle* end = parts + count;
            p->mass = p->mass * 2.0;
            (*p).pos.x += 1.0;
            for (Particle* it = parts; it < end; it++) {
                it->mass += 1.0;
            }
            float* f = i > 3u ? &other[1] : other + 2;
            *f = float(end - p);
        }
    }
}
"""

# Slang input: the importer keeps the buffers as RWStructuredBuffer<T> declarations.
SLANG_SOURCE = """RWStructuredBuffer<float> fin;
RWStructuredBuffer<float> outp;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    float* p = &outp[0] + i;
    *p = fin[i];
    float* q = p - i;
    q[i] = *(q + i) * 4.0f;
    q = q + i;
    *q += 1.0f;
}
"""


def _translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang")


def _lines(code):
    return [" ".join(line.split()) for line in code.splitlines() if line.strip()]


def _compile(tmp_path, code):
    """Compile ``code`` to SPIR-V with slangc and check it with spirv-val, where both are installed."""
    slangc, spirv_val = shutil.which("slangc"), shutil.which("spirv-val")
    if not slangc:
        return
    source, binary = tmp_path / "out.slang", tmp_path / "out.spv"
    source.write_text(code)
    compiled = subprocess.run(
        [slangc, str(source), "-target", "spirv", "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert compiled.returncode == 0, compiled.stderr + code
    if spirv_val:
        checked = subprocess.run(
            [spirv_val, "--target-env", "vulkan1.2", str(binary)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert checked.returncode == 0, checked.stderr + code


def test_a_pointer_to_a_buffer_element_is_its_offset(tmp_path):
    code = _translate(tmp_path, LOCAL)
    lines = _lines(code)
    assert "int p = int(i);" in lines
    assert "outp[uint(p)] = fin[i] * 2.0;" in lines
    assert "outp[uint(p)] += outp[uint(p)] * 4.0 + 1.0;" in lines
    assert "float*" not in code and "*p" not in code
    _compile(tmp_path, code)


def test_pointer_arithmetic_moves_the_offset(tmp_path):
    code = _translate(tmp_path, ARITHMETIC)
    lines = _lines(code)
    for line in (
        "int p = int(i);",
        "outp[uint(p)] = fin[i];",
        "int q = p - int(i);",
        "outp[uint(q + int(i))] = outp[uint(q + int(i))] * 4.0;",
        "q = q + int(i);",
        "outp[uint(q)] += 1.0;",
    ):
        assert line in lines, code
    _compile(tmp_path, code)


def test_a_helper_pointer_parameter_takes_the_offset(tmp_path):
    code = _translate(tmp_path, HELPER)
    lines = _lines(code)
    assert "void store(int p, uint i)" in lines
    assert "data[uint(p + int(i))] = 1.0;" in lines
    assert "int p = 1;" in lines
    assert "data[uint(p)] = 1.0;" in lines
    assert "store(0, 0u);" in lines
    assert "store(p, 2u);" in lines
    _compile(tmp_path, code)


def test_members_loops_conditionals_and_differences(tmp_path):
    code = _translate(tmp_path, STRUCTS)
    lines = _lines(code)
    for line in (
        "int p = int(i);",
        "int end = int(count);",
        "parts[uint(p)].mass = parts[uint(p)].mass * 2.0;",
        "parts[uint(p)].pos.x += 1.0;",
        "for (int it = 0; it < end; it++)",
        "parts[uint(it)].mass += 1.0;",
        "int f = (i > 3u ? 1 : 2);",
        "other[uint(f)] = float(end - p);",
    ):
        assert line in lines, code
    _compile(tmp_path, code)


def test_imported_slang_pointers_into_structured_buffers(tmp_path):
    code = _translate(tmp_path, SLANG_SOURCE, ".slang")
    lines = _lines(code)
    assert "int p = int(i);" in lines
    assert "outp[uint(q + int(i))] = outp[uint(q + int(i))] * 4.0;" in lines
    _compile(tmp_path, code)


@pytest.mark.parametrize(
    "body, names",
    [
        # A pointer into two buffers.
        ("float* p = a; p = b; *p = 1.0;", ["main.p"]),
        # A pointer into a local array.
        ("float arr[4]; float* p = &arr[1]; *p = 1.0; a[0] = arr[1];", ["main.p"]),
        # A pointer passed to a function that returns it.
        ("float* p = pick(a); *p = 1.0;", ["main.p", "pick.p"]),
        # A pointer tested as a condition.
        ("float* p = a; if (p) { *p = 1.0; }", ["main.p"]),
    ],
)
def test_other_pointers_are_still_refused(tmp_path, body, names):
    source = f"""shader S {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        buffer float* b;
        float* pick(float* p) {{ return p; }}
        void main() {{ {body} }}
    }}
}}
"""
    with pytest.raises(SlangLoweringRefused) as refused:
        _translate(tmp_path, source)
    message = str(refused.value)
    for name in names:
        assert f"pointer declaration: '{name}'" in message, message


def test_a_helper_called_with_two_buffers_is_still_refused(tmp_path):
    source = """shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        buffer float* b;
        void store(float* p) { *p = 1.0; }
        void main() { store(a); store(b); }
    }
}
"""
    with pytest.raises(SlangLoweringRefused, match=r"pointer declaration: 'store\.p'"):
        _translate(tmp_path, source)
