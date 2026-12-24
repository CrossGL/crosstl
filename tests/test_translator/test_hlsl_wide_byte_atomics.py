"""Arguments of the 64-bit interlocked members of a byte-address buffer in HLSL output.

``obj.InterlockedAdd64(0u, f)`` with a ``float`` was copied, and DXC converts the value without a warning.
"""

import re
import shutil

import pytest

import crosstl
from crosstl.translator.refusals import DirectXRefusal
from tests.test_translator.test_slang_value_resizes import run_tool

SOURCE = """shader P {{
    {buffer} obj @register(u0);
    RWStructuredBuffer<float> fin @register(u1);
    RWStructuredBuffer<int64_t> words @register(u2);
    compute {{
        @numthreads(1, 1, 1)
        void main(uvec3 tid @gl_GlobalInvocationID) {{
            float f = fin[tid.x];
            double d = double(f);
            bool b = f > 0.0;
            uvec2 v = tid.xy;
            uint n = 0u;
            int i = int(tid.x);
            int64_t s = words[0];
            uint64_t u = uint64_t(words[1]);
            {call}
            words[2] = s;
            words[3] = int64_t(u);
        }}
    }}
}}
"""
MEMBERS = ["Add", "Min", "Max", "And", "Or", "Xor", "Exchange"]


def _translate(tmp_path, call, buffer="RWByteAddressBuffer"):
    path = tmp_path / "program.cgl"
    path.write_text(SOURCE.format(call=call, buffer=buffer), encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        *(
            (f"obj.Interlocked{name}64(0u, f, s);", "value argument")
            for name in MEMBERS
        ),
        ("obj.InterlockedAdd64(0u, d);", "value argument"),
        ("obj.InterlockedMax64(8u, b);", "value argument"),
        ("obj.InterlockedMax64(8u, v);", "value argument"),
        ("obj.InterlockedAdd64(f, u);", "address argument"),
        ("obj.InterlockedCompareExchange64(0u, f, u, u);", "compare value argument"),
        ("obj.InterlockedCompareExchange64(0u, u, b, u);", "value argument"),
        ("obj.InterlockedCompareStore64(0u, u, f);", "value argument"),
        ("obj.InterlockedCompareStore64(0u, u);", "requires 3 argument(s), got 2"),
        ("obj.InterlockedAdd64(0u);", "requires 2 or 3 argument(s), got 1"),
        ("obj.InterlockedAdd64(0u, u, n);", "original argument must be scalar int64_t"),
        ("obj.InterlockedAdd64(0u, u, u + u);", "assignable scalar int64_t"),
    ],
)
def test_an_argument_that_dxc_would_convert_is_refused(tmp_path, call, reason):
    name = re.search(r"Interlocked\w+", call).group()
    match = rf"interlocked member '{name}' .*{re.escape(reason)}"
    with pytest.raises(DirectXRefusal, match=match):
        _translate(tmp_path, call)


def test_a_read_only_buffer_is_refused(tmp_path):
    with pytest.raises(DirectXRefusal, match="cannot write readonly ByteAddressBuffer"):
        _translate(tmp_path, "obj.InterlockedAdd64(0u, u);", "ByteAddressBuffer")


def test_integer_values_keep_their_operation(tmp_path):
    calls = [f"obj.Interlocked{name}64(tid.x * 8u, u, u);" for name in MEMBERS]
    calls += ["obj.InterlockedMax64(0u, s, s);", "obj.InterlockedMin64(0u, s);"]
    calls += ["obj.InterlockedAdd64(0u, i);", "obj.InterlockedOr64(0u, 5u);"]
    calls += ["obj.InterlockedCompareExchange64(0u, u, u + u, u);"]
    calls += ["obj.InterlockedCompareStore64(0u, s, s);"]
    code = _translate(tmp_path, "\n".join(calls))
    assert code.count("obj.Interlocked") == len(calls), code
    if shutil.which("dxc") is None:
        return
    shader = tmp_path / "program.hlsl"
    shader.write_text(code, encoding="utf-8")
    output = run_tool(["dxc", "-T", "cs_6_6", "-E", "CSMain", str(shader)]).stdout
    operations = re.findall(
        r"= call i64 @dx\.op\.atomicBinOp.*?%\d+, i32 (\d+)", output
    )
    # Add, UMin, UMax, And, Or, Xor, Exchange; then IMax and IMin of the signed value.
    assert operations == [*"0671238", *"54", *"02"], output
