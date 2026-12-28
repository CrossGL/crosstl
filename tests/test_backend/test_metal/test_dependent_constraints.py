"""Type tests of an argument that names a template parameter without a value."""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalTemplateSpecializationError

# ``Pair<T>`` names a ``T`` that nothing declares. Bound to the ``T`` of a type test, it wrapped itself once more at
# each use, and the evaluation took a time without bound.
SOURCE = """
template <typename T, typename E = void> struct is_plain { static constant constexpr bool value = false; };
template <typename T> constexpr constant bool is_plain_t = is_plain<T>::value;
template <typename O, typename E = void> struct is_op { static constant constexpr bool value = false; };
template <typename E = void> struct Reducer;
template <typename O, ushort N, typename T>
struct Reducer<O, N, T, typename metal::enable_if_t<!is_op<O>::value && is_plain_t<T>>> {};
template <typename T, typename O, ushort N> struct Block { Reducer<O, N, T> inner; };
template <typename T> struct is_plain<Pair<T>, typename metal::enable_if_t<is_plain_t<T>>> { static constant constexpr bool value = true; };
Block<Pair<T>, Op, N> reduce(shared);
"""


def test_an_argument_does_not_bind_a_parameter_to_itself(tmp_path):
    path = tmp_path / "fragment.metal"
    path.write_text(SOURCE, encoding="utf-8")
    with pytest.raises(
        MetalTemplateSpecializationError, match="has not been evaluated"
    ):
        crosstl.translate(str(path), "metal", format_output=False)
