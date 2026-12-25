"""WGSL output of memory that shares its structure with atomic memory, and of blends of plain numbers."""

import pytest

import crosstl
from tools.coverage import validators

TABLE = """shader Table {
    struct Entry { uint key; uint value; };
    struct Page { Entry[4] entries; };
    compute {
        RWStructuredBuffer<Page> table @binding(0);
        StructuredBuffer<Page> added @binding(1);
        layout(local_size_x = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Entry found = added[i].entries[1];
            uint before = atomicCompSwap(table[0].entries[i].key, 0u, found.key);
            if (before == 0u) { table[0].entries[i].value = found.value; }
        }
    }
}
"""


def _wgsl(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


def _check(code):
    if not validators.command("naga"):
        pytest.skip("no WGSL compiler is installed")
    result = validators.validate("wgsl", code, "compute")
    assert result.accepted, result.log


def test_only_the_atomic_buffer_has_a_structure_with_atomics(tmp_path):
    code = _wgsl(tmp_path, TABLE)
    assert "table: array<Page_atomic>;" in code
    assert "added: array<Page>;" in code
    assert "entries: array<Entry_atomic, 4>" in code
    assert "var found: Entry = added[i].entries[1];" in code
    assert code.count("atomic<u32>") == 1
    _check(code)


def test_a_structure_of_atomic_memory_alone_keeps_its_name(tmp_path):
    code = _wgsl(
        tmp_path,
        TABLE.replace("StructuredBuffer<Page> added", "StructuredBuffer<uint> added")
        .replace("Entry found = added[i].entries[1];", "uint found = added[i];")
        .replace("found.key", "found")
        .replace("found.value", "found"),
    )
    assert "table: array<Page>;" in code
    assert "_atomic" not in code
    _check(code)


@pytest.mark.parametrize(
    "call, written",
    [
        ("mix(2.0, 4.0, 0.5)", "mix(f32(2.0), 4.0, 0.5)"),
        ("smoothstep(0.0, 1.0, 0.25)", "smoothstep(f32(0.0), 1.0, 0.25)"),
        ("mix(2.0, 4.0, data[1])", "mix(2.0, 4.0, data[1])"),
    ],
)
def test_a_blend_of_numbers_has_a_type(tmp_path, call, written):
    code = _wgsl(
        tmp_path,
        """shader Blend { compute {
            RWStructuredBuffer<float> data @binding(0);
            layout(local_size_x = 1) in;
            void main() { data[0] = CALL * data[2]; }
        } }""".replace("CALL", call),
    )
    assert written in code
    _check(code)
