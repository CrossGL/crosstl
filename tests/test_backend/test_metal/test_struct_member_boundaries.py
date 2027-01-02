"""Statement boundaries inside Metal structures."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


class _Body(str):
    """Count indexed reads and copied tails without timing the parser."""

    reads = 0
    copied = 0

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if isinstance(key, slice):
            self.copied += len(value)
        else:
            self.reads += 1
        return value


@pytest.mark.parametrize("template", [False, True])
def test_fields_and_prototypes_stop_at_their_own_semicolon(template):
    declarations = _Body(
        "".join(
            f"template <typename T> T f{i}(T x);" if template else f"int f{i}[2];"
            for i in range(96)
        )
    )
    prototypes = set()
    fields, _, methods, templates, *_ = MetalPreprocessor()._split_struct_body(
        "Data", declarations, 0, prototypes
    )
    assert not methods and not templates
    names = {f"f{i}" for i in range(96)}
    assert (fields, prototypes) == ((set(), names) if template else (names, set()))
    assert declarations.reads < 16 * len(names)
    assert declarations.copied < 4 * len(declarations)


def test_templates_and_constructors_keep_their_member_spans():
    body = """private: int a;
protected: int b{1};
public: template <typename T> T f(T x /* { */);
template <typename T> T g(T x) const thread { return x; }
A() : a(2), b{3} {}
int next() const thread { return a; }
"""
    prototypes = set()
    fields, _, methods, templates, members, constructors, spans, _ = (
        MetalPreprocessor()._split_struct_body("A", body, 31, prototypes)
    )
    assert fields == {"a", "b"}
    assert prototypes == {"f"}
    assert [m.name for m in methods] == ["next"]
    assert [m.name for m in templates] == ["g"]
    assert len(constructors) == 1
    assert [m.name for m in members] == ["a", "b"]
    assert [body[start - 31 : end - 31].strip() for start, end in spans] == [
        "return x;",
        "",
        "return a;",
    ]
