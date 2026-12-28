"""Keep the device address, vector atomic and previous value of Slang's half additions."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.translator.semantics.member_placements import MemberPlacementError

SCALAR = "InterlockedAddF16Emulated"
PAIR = "InterlockedAddF16x2"


def _source(op, location):
    kind = "half2" if op == PAIR else "half"
    declaration = f"uniform {kind}* ptr;"
    param = ""
    dest = "ptr"
    if location == "generic":
        declaration = f"Ptr<{kind}> ptr;"
    elif location == "push":
        declaration = ""
        param = f"uniform {kind}* ptr, "
    elif location == "integer":
        declaration = "uniform uint64_t address;"
        dest = f"({kind}*)address"
    elif location == "indexed":
        dest = "&ptr[i]"
    value = "half2(half(fin[i]), half(fin[i + 1u]))" if op == PAIR else "half(fin[i])"
    result = "old.x + old.y" if op == PAIR else "old"
    return f"""RWStructuredBuffer<float> fin;
RWStructuredBuffer<uint> outp;
{declaration}
[shader("compute")] [numthreads(1, 1, 1)]
void main({param}uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    {kind} increment = {value};
    {kind} old;
    {op}({dest}, increment, old);
    outp[i] = asuint(float({result}));
}}"""


def _translate(tmp_path, source, backend="cgl", suffix="slang"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend, format_output=False)


def _check_module(tmp_path, source, op, push):
    path = tmp_path / "module.slang"
    path.write_text(source, encoding="utf-8")
    binary = path.with_suffix(".spv")
    subprocess.run(
        [
            "slangc",
            str(path),
            "-target",
            "spirv",
            "-profile",
            "spirv_1_5",
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(binary)], check=True)
    text = subprocess.check_output(["spirv-dis", str(binary)], text=True)
    # The global block consumes binding 0. Push constants consume no descriptor.
    first = 0 if push else 1
    assert f"OpDecorate %fin Binding {first}\n" in text
    assert f"OpDecorate %outp Binding {first + 1}\n" in text
    assert len(re.findall(r"OpDecorate %\w+ Binding ", text)) == 2 + first
    assert ("OpVariable " in text and " PushConstant\n" in text) == push
    assert "OpCapability AtomicFloat16VectorNV" in text
    results = re.findall(r"(%\w+) = OpAtomicFAddEXT %v2half ", text)
    if op == SCALAR:
        # Both arms of the address-alignment test select the old value of the lane updated.
        assert len(results) == 2
        assert sorted(
            re.findall(
                r"OpCompositeExtract %half (?:" + "|".join(results) + r") ([01])\b",
                text,
            )
        ) == ["0", "1"]
    else:
        assert len(results) == 1
        assert re.search(r"OpStore %\w+ " + results[0] + r"\b", text)


@pytest.mark.parametrize("op", [SCALAR, PAIR])
@pytest.mark.parametrize(
    "location", ["global", "generic", "push", "indexed", "integer"]
)
def test_half_add_reaches_the_same_device_address(tmp_path, op, location):
    source = _source(op, location)
    cgl = _translate(tmp_path, source)
    assert cgl.count(f"{op}(") == 1
    assert ", increment, old);" in cgl
    assert "atomicAdd(" not in cgl
    assert (
        "cbuffer EntryPointParams @push_constant" in cgl
        if location == "push"
        else "cbuffer GlobalParams @vk_binding(0, 0)" in cgl
    )
    direct = _translate(tmp_path, source, "slang")
    roundtrip = _translate(tmp_path, cgl, "slang", "cgl")
    for shader in (direct, roundtrip):
        assert shader.count(f"{op}(") == 1
        assert ", increment, old);" in shader
        assert "asuint(float(" in shader
    if all(shutil.which(name) for name in ("slangc", "spirv-val", "spirv-dis")):
        for shader in (source, direct, roundtrip):
            _check_module(tmp_path, shader, op, location == "push")


@pytest.mark.parametrize(
    "before,after,reason",
    [
        (", increment, old);", ", increment);", "takes 3 arguments"),
        ("half* ptr;", "float* ptr;", "half.*device pointer"),
        ("half* ptr;", "half2* ptr;", "half.*device pointer"),
        ("half* ptr;", "half ptr;", "half.*device pointer"),
        (", old);", ", half(0));", "writable previous value"),
    ],
)
def test_invalid_device_atomic_is_refused(tmp_path, before, after, reason):
    with pytest.raises(SlangImportRefused, match=reason):
        _translate(tmp_path, _source(SCALAR, "global").replace(before, after))


def test_user_function_retains_its_own_signature(tmp_path):
    declaration = f"void {SCALAR}(int x, out int before) {{ before = x + 1; }}"
    source = declaration + f"""
RWStructuredBuffer<int> result;
[shader("compute")] [numthreads(1, 1, 1)]
void main() {{ int before; {SCALAR}(2, before); result[0] = before; }}
"""
    for target in ("cgl", "slang"):
        assert f"{SCALAR}(2, before);" in _translate(tmp_path, source, target)


def test_a_device_pointer_in_a_push_constant_block_needs_eight_byte_alignment(tmp_path):
    source = _translate(tmp_path, _source(SCALAR, "push"))
    source = source.replace("half* ptr;", "half* ptr @offset(4);")
    with pytest.raises(MemberPlacementError, match="std430 alignment 8"):
        _translate(tmp_path, source, "slang", "cgl")
