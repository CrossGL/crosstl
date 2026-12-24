"""Row-major matrices of GLSL blocks on targets without a matrix order of their own (WGSL, CUDA, HIP, Mojo).

GLSL's ``row_major`` on a block or on a structure member of one reaches every matrix the structure holds (GLSL 4.60
section 4.4.5). These targets store a row-major matrix as its transpose, but a structure's matrices lost the order,
and so did the members of a constant block in CUDA, HIP and Mojo output: each was read transposed.
"""

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 460
struct Rows { mat3 m; vec2 w; };
struct Outer { Rows r[2]; vec4 k; };
layout(local_size_x = 1) in;
layout(std140, row_major, binding = 0) uniform U { Rows u; Outer o; mat4 plain; };
layout(std430, binding = 1) buffer B1 { layout(row_major) Rows items[]; };
layout(std430, binding = 2) buffer B2 { float res[]; };
void main() {
    res[0] = u.m[1][2];
    res[1] = o.r[1].m[0][1];
    res[2] = plain[2][1];
    res[3] = items[1].m[2][0];
    res[4] = u.m[2].x;
    res[5] = (plain * vec4(1.0, 0.0, 0.0, 0.0)).w;
    items[0].m[1][2] = 7.0;
}
"""


def _translate(tmp_path, backend):
    path = tmp_path / "shader.comp"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "backend, reads",
    [
        (
            "wgsl",
            [
                "_U.registers[2].xyz[1]",
                "_U.registers[9].xyz[0]",
                "items[1].m[0][2]",
                "items[0].m[2][1] = 7.0;",
            ],
        ),
        *(
            (
                backend,
                [
                    "u.m[2].y",
                    "o.r[1].m[1].x",
                    "plain[1].z",
                    "items[1].m[0].z",
                    "transpose(plain) * ",
                    "items[0].m[2].y = 7.0",
                ],
            )
            for backend in ("cuda", "hip")
        ),
        (
            "mojo",
            [
                "u.m.c2[1]",
                "o.r[1].m.c1[0]",
                "plain.c1[2]",
                "b1[1].m.c0[2]",
                "b1[0].m.c2[1] = 7.0",
                "transpose(plain) * ",
            ],
        ),
    ],
)
def test_block_matrices_are_read_by_rows(tmp_path, backend, reads):
    code = _translate(tmp_path, backend)
    for read in reads:
        assert read in code, read


def test_wgsl_is_valid(tmp_path):
    code = _translate(tmp_path, "wgsl")
    if not validators.available("wgsl"):
        pytest.skip("naga is not installed")
    verdict = validators.validate("wgsl", code, "compute")
    assert verdict.accepted, verdict.log
