"""A host-supplied pointer occupies a slot even when declared directly in a constant block."""

import re
import shutil
import subprocess

import pytest

import crosstl


@pytest.mark.parametrize("local", [False, True], ids=["module", "stage"])
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_constant_block_keeps_the_pointer_and_following_member(tmp_path, local, nested):
    members = "float* address; uint index;"
    block = "cbuffer Addresses { " + ("Params params;" if nested else members) + " }"
    prefix = "params." if nested else ""
    path = tmp_path / "addresses.cgl"
    path.write_text(
        f"""shader Inspect {{
    {f"struct Params {{ {members} }}" if nested else ""}
    {"" if local else block}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        {block if local else ""}
        buffer float* outp;
        void main() {{ outp[0] = {prefix}address[{prefix}index]; }}
    }}
}}""",
        encoding="utf-8",
    )
    text = crosstl.translate(str(path), "slang", format_output=False)
    assert re.search(r"float\* address;\s*uint index;", text)
    assert f"{prefix}address[{prefix}index]" in text
    if shutil.which("slangc"):
        source = path.with_suffix(".slang")
        source.write_text(text, encoding="utf-8")
        binary = path.with_suffix(".spv")
        subprocess.run(
            [
                "slangc",
                str(source),
                "-target",
                "spirv",
                "-profile",
                "spirv_1_5",
                "-o",
                str(binary),
            ],
            check=True,
        )
        if shutil.which("spirv-val"):
            subprocess.run(
                ["spirv-val", "--target-env", "vulkan1.2", str(binary)], check=True
            )
        if shutil.which("spirv-dis"):
            assembly = subprocess.check_output(["spirv-dis", str(binary)], text=True)
            assert re.search(r"OpMemberDecorate %\w+ 1 Offset 8\b", assembly)
