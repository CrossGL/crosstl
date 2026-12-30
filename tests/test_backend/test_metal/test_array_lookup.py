"""Finding the array that a call passes: which declaration of a name a place sees, and how often the text is read.

A library with a kernel for each type repeats the names of its arrays in hundreds of functions. The calls of the
templates that take an array by reference looked for the declaration from the start of the file each time, which was
half of the time that the import of PyTorch's ``Sort.metal`` took.
"""

import pytest

from crosstl.backend.Metal import array_reference_parameters
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

SCOPES = """
constant int table[3] = {1, 2, 3};
void first(threadgroup float (&tile)[4][8], device float* data [[buffer(0)]], const float sizes[2]) {
    float a[4], b[2] = {0, 1}, c[] = {1, 2, 3};
    {
        half a[5];
        use(/*inner*/);
    }
    use(/*after*/);
    values.a[1] = 0; pointer->a[2] = 1;
    return a[i];
}
void second(int a, thread int* b) { b[1] = a; use(/*second*/); }
"""


def _lookup(name, marker):
    preprocessor = MetalPreprocessor()
    masked = preprocessor._mask_comments_and_literals(SCOPES)
    position = SCOPES.index(f"/*{marker}*/") - 1
    found = array_reference_parameters._declared_array(
        preprocessor, masked, name, position
    )
    return None if found is None else (found.element, found.extents)


@pytest.mark.parametrize(
    "name, marker, expected",
    [
        ("a", "inner", ("half", ["5"])),
        ("a", "after", ("float", ["4"])),
        ("b", "after", ("float", ["2"])),
        ("c", "after", ("float", ["3"])),
        ("tile", "after", ("float", ["4", "8"])),
        ("sizes", "after", ("float", ["2"])),
        ("table", "second", ("int", ["3"])),
        # A buffer's attribute is no length, and the names of `second` are no arrays.
        ("data", "after", None),
        ("a", "second", None),
        ("b", "second", None),
    ],
)
def test_a_call_sees_the_declaration_of_its_scope(name, marker, expected):
    found = _lookup(name, marker)
    if found is not None:
        found = (found[0].split()[-1], found[1])
    assert found == expected


def test_the_uses_of_a_name_are_read_once(monkeypatch):
    functions, uses = 40, 20
    code = "\n".join(
        f"void f{index}() {{ float data[{index + 1}]; {'x = data[0]; ' * uses} use(data); }}"
        for index in range(functions)
    )
    read = []
    declared_type = array_reference_parameters._declared_type
    monkeypatch.setattr(
        array_reference_parameters,
        "_declared_type",
        lambda *arguments: read.append(1) or declared_type(*arguments),
    )
    preprocessor = MetalPreprocessor()
    position = -1
    for index in range(functions):
        position = code.index("use(data)", position + 1)
        found = array_reference_parameters._declared_array(
            preprocessor, code, "data", position + len("use")
        )
        assert found.extents == [str(index + 1)]
    assert len(read) == functions * (uses + 1)
