"""Write ``crosstl/backend/SPIRV/binary_grammar.json``, the table that the reader of binary SPIR-V modules uses.

It holds the names and operands of Khronos' machine-readable grammar (KhronosGroup/SPIRV-Headers,
``include/spirv/unified1``) in a shorter form::

    python tools/spirv_binary_grammar.py SPIRV-HEADERS/include/spirv/unified1
"""

import json
import sys
from pathlib import Path

OUTPUT = (
    Path(__file__).resolve().parents[1] / "crosstl/backend/SPIRV/binary_grammar.json"
)
SETS = {
    "GLSL.std.450": "extinst.glsl.std.450.grammar.json",
    "OpenCL.std": "extinst.opencl.std.100.grammar.json",
    "NonSemantic.Shader.DebugInfo.100": (
        "extinst.nonsemantic.shader.debuginfo.100.grammar.json"
    ),
    "NonSemantic.DebugPrintf": "extinst.nonsemantic.debugprintf.grammar.json",
    "NonSemantic.DebugBreak": "extinst.nonsemantic.debugbreak.grammar.json",
    "OpenCL.DebugInfo.100": "extinst.opencl.debuginfo.100.grammar.json",
    "SPV_AMD_gcn_shader": "extinst.spv-amd-gcn-shader.grammar.json",
    "SPV_AMD_shader_ballot": "extinst.spv-amd-shader-ballot.grammar.json",
    "SPV_AMD_shader_explicit_vertex_parameter": (
        "extinst.spv-amd-shader-explicit-vertex-parameter.grammar.json"
    ),
    "SPV_AMD_shader_trinary_minmax": (
        "extinst.spv-amd-shader-trinary-minmax.grammar.json"
    ),
}


def _operands(operands):
    return " ".join(o["kind"] + (o.get("quantifier") or "") for o in operands)


def _value(value):
    return int(value, 0) if isinstance(value, str) else value


def _first_names(entries, number, name, operands):
    """``{number: [name, operands]}``; of several names for one number the first one stays."""
    found = {}
    for entry in entries:
        spelled = _operands(entry.get(operands) or [])
        found.setdefault(
            str(_value(entry[number])),
            [entry[name], spelled] if spelled else [entry[name]],
        )
    return found


def grammar(directory):
    core = json.loads((directory / "spirv.core.grammar.json").read_text("utf-8"))
    version = f"{core['major_version']}.{core['minor_version']}"
    kinds = {
        kind["kind"]: _first_names(
            kind["enumerants"], "value", "enumerant", "parameters"
        )
        for kind in core["operand_kinds"]
        if "enumerants" in kind
    }
    return {
        "notice": " ".join(line for line in core["copyright"] if line),
        "source": (
            f"SPIR-V {version} revision {core['revision']}, KhronosGroup/SPIRV-Headers"
        ),
        "masks": [
            kind["kind"]
            for kind in core["operand_kinds"]
            if kind["category"] == "BitEnum"
        ],
        "kinds": kinds,
        "instructions": _first_names(
            core["instructions"], "opcode", "opname", "operands"
        ),
        "sets": {
            name: {
                str(entry["opcode"]): entry["opname"]
                for entry in json.loads((directory / file).read_text("utf-8"))[
                    "instructions"
                ]
            }
            for name, file in SETS.items()
        },
    }


def main():
    table = grammar(Path(sys.argv[1]))
    lines = []
    for key, value in table.items():
        if isinstance(value, dict):
            rows = ",\n".join(
                f"  {json.dumps(name)}: {json.dumps(row, separators=(',', ':'))}"
                for name, row in value.items()
            )
            lines.append(f"{json.dumps(key)}: {{\n{rows}\n}}")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value)}")
    OUTPUT.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
