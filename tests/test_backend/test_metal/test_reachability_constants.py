"""The Metal reachability pass needs integral constants for conditional aliases."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


class _CountingPreprocessor(MetalPreprocessor):
    tables = 0

    def _collect_local_integral_constant_bindings(self, *args, **kwargs):
        self.tables += 1
        return super()._collect_local_integral_constant_bindings(*args, **kwargs)


def _types(preprocessor, code):
    context = preprocessor._reachability_type_context(code, [], [])
    return {
        name: [str(value) for _, value in entries]
        for name, entries in context.local_variable_types.items()
    }


def test_ordinary_auto_types_need_no_constant_table():
    preprocessor = _CountingPreprocessor()
    code = """
    constexpr int count = 4;
    using Unused = metal::conditional_t<count, int, float>;
    using Scalar = float;
    kernel void run() {
        auto value = Scalar(1);
        auto copy = value;
    }
    """
    types = _types(preprocessor, code)
    assert types["value"] == types["copy"] == ["float"]
    assert preprocessor.tables == 0


@pytest.mark.parametrize(
    "selector",
    [
        "metal::conditional_t<choice, float, int>",
        "typename metal::conditional<choice, float, int>::type",
    ],
)
def test_conditional_auto_types_share_one_table_only_within_their_source(selector):
    preprocessor = _CountingPreprocessor()
    for expected_tables, (choice, expected_type) in enumerate(
        [(1, "float"), (0, "int")], start=1
    ):
        code = f"""
        constexpr int choice = {choice};
        using Base = {selector};
        using Value = Base;
        kernel void run() {{
            auto first = Value(1);
            auto second = Value{{2}};
            auto copy = first;
        }}
        """
        types = _types(preprocessor, code)
        assert types["first"] == types["second"] == types["copy"] == [expected_type]
        assert preprocessor.tables == expected_tables
