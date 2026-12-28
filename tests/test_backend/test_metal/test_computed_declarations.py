"""Comments in declarators and labels have no effect on Metal constant evaluation."""

from crosstl.backend.Metal.computed_constants import fold_computed_calls
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


def test_comments_can_separate_declarator_tokens_and_label_expressions():
    source = """constexpr int /* group size */ width();
constexpr int width() /* in lanes */ { int n = 4; n += 4; return n; }
constexpr int group() { return 2; }
int read(int x) {
    switch (x) {
        case /* tile: small */ group(): return width();
        default: return 0;
    }
}"""
    expected = source.replace("group(): return width();", "2: return 8;")
    assert fold_computed_calls(MetalPreprocessor(), source) == expected
