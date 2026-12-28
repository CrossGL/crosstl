"""String literals in Metal output go to pointers to ``const`` characters, as C++ requires."""

import re

import crosstl
from crosstl.translator.codegen.metal_string_literals import (
    read_only_character_pointers,
)

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Message { char text[64]; int line; };
struct Named { constant const char* name; int n; };
static uint copy(device char* to, constant const char* from, uint n) {
  uint i = 0;
  while (i < n && from[i] != 0) { to[i] = from[i]; i++; }
  return i;
}
constant const char* pick(constant const char* a, constant const char* b, bool first) { return first ? a : b; }
template <typename T>
static uint store(device Message& m, T from) { return copy(m.text, from, 9u); }
kernel void report(device Message* m [[buffer(0)]], constant char* given [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  if (i > 3) { copy(m->text, "a // \\"b\\"", 3u); store(*m, "other"); }
  constant const char* chosen = pick("a", given, i > 1);
  copy(m->text, chosen, 2u);
  Named named = {"x", 2};
  copy(m->text, named.name, 2u);
}
"""


def test_every_pointer_a_literal_can_reach_is_const(tmp_path):
    path = tmp_path / "report.metal"
    path.write_text(SOURCE, encoding="utf-8")
    output = re.sub(r"\s*\*\s*", "* ", crosstl.translate(str(path), "metal"))
    assert not re.search(r"(?<!const )constant char\*", output)
    assert re.search(
        r"const char\* pick\(constant const char\* a|const constant char\* pick\(constant const",
        output,
    )
    assert "constant const char* name;" in output
    assert "constant const char* chosen = pick(" in output
    assert "device char* to" in output


def test_programs_without_literals_are_left_alone():
    code = (
        '// a "comment"\n#include "x.h"\nvoid f(constant char* p, constant char q);\n'
    )
    assert read_only_character_pointers(code) == code
    written = read_only_character_pointers(code + 'void g() { f("x", 1); }\n')
    assert "f(constant const char* p, constant char q)" in written
    assert read_only_character_pointers(written) == written
