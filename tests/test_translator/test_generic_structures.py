"""Every structure that a generic function or a buffer makes from a generic one is declared."""

import pytest

import crosstl
from tools.coverage import validators

TARGETS = ["cuda", "hip", "opencl", "rust", "mojo", "hlsl", "glsl", "wgsl", "spirv"]

FROM_A_FUNCTION = """
shader main {
    struct Box<T> { T x; };
    buffer float* results;
    T roundtrip<T>(T v) { Box<T> b; b.x = v; return b.x; }
    Box<T> wrap<T>(T v) { Box<T> b; b.x = v; return b; }
    compute {
        layout(local_size_x = 1) in;
        void main() {
            let c = wrap<float>(2.0);
            results[0] = roundtrip<float>(1.0) + c.x;
        }
    }
}
"""

IN_A_BUFFER = """
shader main {
    struct Box<T> { T x; T y; };
    struct Pair<A, B> { Box<A> first; B second; };
    buffer Box<float>* boxes;
    buffer Pair<uint, float>* pairs;
    buffer float* results;
    compute {
        layout(local_size_x = 1) in;
        void main() {
            results[0] = boxes[0].x + float(pairs[1].first.y) + pairs[0].second;
            boxes[1].x = 2.0;
        }
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source", [FROM_A_FUNCTION, IN_A_BUFFER])
def test_it_is_declared(tmp_path, source, target):
    path = tmp_path / "generic.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target not in ("rust", "mojo"):
        assert "Box<" not in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
