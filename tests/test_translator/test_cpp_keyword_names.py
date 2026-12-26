"""Names of a program that C++ reserves are renamed in CUDA and HIP output."""

import re

import pytest

import crosstl

SOURCE = """
shader keywords {
    struct Pair { float new; float template; };
    float delete(float class) { return class * 2.0; }
    compute {
        layout(local_size_x = 1) in;
        void main(RWStructuredBuffer<float> values @ binding(0)) {
            Pair and;
            and.new = values[0];
            and.template = 1.0;
            float new_ = 3.0;
            float operator = delete(and.new) + new_;
            values[0] = operator + and.template;
        }
    }
}
"""


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_cpp_keywords_are_renamed(tmp_path, target):
    path = tmp_path / "keywords.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    written = crosstl.translate(str(path), backend=target, format_output=False)
    body = written[written.index("struct Pair") :]
    assert not re.search(r"\b(new|template|delete|class|and|operator)\b", body)
    # ``new_`` is the program's own.
    assert "new__" in body
