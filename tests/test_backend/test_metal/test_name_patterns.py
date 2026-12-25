"""``any_name`` finds the same names as a plain list of alternatives, in time that does not grow with their number."""

import re

import pytest

from crosstl.backend.Metal.declarator_lists import split_struct_declarator_lists
from crosstl.backend.Metal.name_patterns import any_name

NAMES = ["add", "add_float", "add_float_2", "sub", "s", "Tile_1_2", "Tile_1", "_x"]


def _found(pattern, text):
    return [match.group() for match in re.finditer(pattern, text)]


@pytest.mark.parametrize(
    "prefix, suffix", [(r"\b", r"\b"), (r"(?<![\w:.])", r"\s*[<(]")]
)
def test_a_prefix_tree_finds_the_names_a_list_finds(prefix, suffix):
    text = " ".join(
        f"{before}{name}{after}"
        for name in [*NAMES, "ad", "add_", "add_float_", "subs", "Tile", "x", "_"]
        for before in ("", "x", "a::", "a.")
        for after in (" ", "(", " <", "_", "1", "x(")
    )
    listed = "|".join(sorted(NAMES, key=len, reverse=True))
    expected = _found(rf"{prefix}(?:{listed}){suffix}", text)
    assert expected
    assert _found(rf"{prefix}{any_name(NAMES)}{suffix}", text) == expected
    assert _found(rf"{prefix}(?:{any_name(NAMES)}){suffix}", text) == expected


def test_names_that_are_not_identifiers_are_listed_in_order():
    assert any_name(["a::b", "a"]) == "a::b|a"
    assert any_name(["operator+"]) == r"operator\+"
    assert any_name([]) == ""


def test_names_that_branch_at_every_character():
    names = ["a" * length for length in range(1, 200)]
    pattern = re.compile(rf"\b{any_name(names)}\b")
    assert pattern.findall(" ".join([*names, "a" * 200])) == names


def test_thousands_of_structures_do_not_slow_down_a_search():
    names = [f"Kernel_{index}_of_a_family" for index in range(3000)]
    # A plain list would try each of the names at each position; the tree reads what they share once.
    assert any_name(names).count("Kernel_") == 1
    code = "".join(f"void f{i}() {{ {name} a, b; }}\n" for i, name in enumerate(names))
    split = split_struct_declarator_lists(code, names)
    assert split.count("; Kernel_") == 3000
    assert "Kernel_2999_of_a_family a; Kernel_2999_of_a_family b;" in split
