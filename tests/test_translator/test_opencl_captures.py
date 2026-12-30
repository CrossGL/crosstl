"""Reachable buffers of nested OpenCL C helpers follow the kernel's binding order."""

import crosstl
from crosstl.translator.codegen.opencl_codegen import OpenCLCodeGen
from tools.coverage import validators


def _opencl(tmp_path, helpers, result):
    path = tmp_path / "probe.cgl"
    path.write_text(
        f"""shader Probe {{ compute {{
            layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
            buffer int* a;
            buffer int* b;
            buffer int* outp;
            {helpers}
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                outp[i] = {result};
            }}
        }} }}""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log
    return code


def test_shared_callee_keeps_each_buffer_once_in_binding_order(tmp_path):
    code = _opencl(
        tmp_path,
        """
        int pick(uint i) { return b[i]; }
        int left(uint i) { return pick(i) + a[i]; }
        int right(uint i) { return pick(i) * 2; }
        int combine(uint i) { return right(i) - left(i); }
        """,
        "combine(i)",
    )
    assert "int pick(uint i, __global int* b)" in code
    assert "int right(uint i, __global int* b)" in code
    assert "int left(uint i, __global int* a, __global int* b)" in code
    assert "int combine(uint i, __global int* a, __global int* b)" in code
    assert "right(i, b) - left(i, a, b)" in code
    assert "outp[i] = combine(i, a, b);" in code


def test_long_chains_do_not_revisit_covered_edges(tmp_path, monkeypatch):
    # Count visits to actual call edges, independently of machine speed.
    visits = 0
    original = OpenCLCodeGen._callees

    class Edges(set):
        def __iter__(self):
            nonlocal visits
            for callee in super().__iter__():
                visits += 1
                yield callee

    def edges(generator, body):
        return Edges(original(generator, body))

    monkeypatch.setattr(OpenCLCodeGen, "_callees", edges)
    count = 24
    helpers = ["int f0(uint i) { return b[i]; }"]
    for i in range(1, count):
        helpers.append(f"int f{i}(uint j) {{ return f{i-1}(j)+1; }}")
    code = _opencl(tmp_path, "\n".join(helpers), f"f{count-1}(i)")
    assert f"outp[i] = f{count-1}(i, b);" in code
    assert count <= visits <= count * 3
