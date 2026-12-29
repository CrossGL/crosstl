"""Vulkan fragment comparisons with a fixed, descriptor-free graphics interface."""

from __future__ import annotations

import re
from pathlib import Path

from . import lowering, rustgpu, validators
from .model import DIRECTIONS, PAIR, Feature, Result

LANGUAGES = frozenset({"glsl", "hlsl", "slang", "spirv", "wgsl", "rust"})
_INTERPOLATION = {
    "flat-interpolation": "Flat",
    "noperspective-interpolation": "NoPerspective",
}
PROBES = {
    **dict.fromkeys(_INTERPOLATION, "graphics"),
    "fragment": "stage",
    "discard": "control-flow",
    "front-facing": "graphics",
    "primitive-id": "graphics",
    "fragment-coordinate": "graphics",
    "multiple-render-targets": "graphics",
}
NOT_SELECTED = "no Vulkan runtime was selected for a fragment draw"


def _supported(language: str, target: str, name: str) -> bool:
    if language == "rust":
        return (
            name in rustgpu.FRAGMENT_PROFILES
            and target == rustgpu.FRAGMENT_PROFILES[name]
        )
    return language in LANGUAGES and target == ""


def supports(feature: Feature) -> bool:
    return (
        _supported(feature.language, feature.target, feature.name)
        and feature.stage == "fragment"
        and feature.signature is None
        and not feature.extension
        and not feature.counterpart
        and PROBES.get(feature.name) == feature.category
    )


def accepts(result: Result) -> bool:
    if not supports(result.feature) or result.reference:
        return False
    if result.direction == PAIR:
        return (
            _supported(result.into, result.partner_target, result.feature.name)
            and result.into != result.feature.language
        )
    return (
        result.direction in DIRECTIONS and not result.into and not result.partner_target
    )


def tools(results: list[Result]) -> set[str]:
    """All stages of a draw can involve compilers outside the target row."""
    compilers = set()
    for row in results:
        if accepts(row) and any(
            device.startswith("vulkan-")
            for device in (row.runtime, *row.runtime_failures)
        ):
            compilers.update(("glslangValidator", "spirv-as", "spirv-dis", "spirv-val"))
            compilers.add(validators.TOOLS[row.feature.language])
            if row.into:
                compilers.add(validators.TOOLS[row.into])
    return compilers


def _primitive(x: int, y: int) -> int:
    # Each half is a quad split along its descending diagonal. No pixel
    # center lies on the edge. The first two primitives cover the left half.
    return 2 * (x // 2) + int(2 * (x % 2) + y >= 3)


def expected(name: str):
    """Expected RGBA32F words in attachment, row, column and channel order."""
    import numpy as np

    values = []
    for attachment in range(2 if name == "multiple-render-targets" else 1):
        for y in range(4):
            for x in range(4):
                u, v = (x + 0.5) / 4, (y + 0.5) / 4
                if name == "flat-interpolation":
                    # The first vertex supplies the flat UV, even on the back face.
                    u, v = ((0, 0), (0, 1), (0.5, 0), (1, 0))[_primitive(x, y)]
                if name == "discard" and x < 2:
                    values.extend((-11, -12, -13, -14))
                elif name == "primitive-id":
                    values.extend((u, v, _primitive(x, y), 1))
                elif name == "fragment-coordinate":
                    values.extend((u + (x + 0.5) / 2, v + (y + 0.5) / 2, 0.375, 1))
                elif attachment or (name == "front-facing" and x >= 2):
                    values.extend((v, u, 1, 1))
                else:
                    values.extend((u, v, 0, 1))
    return np.asarray(values, dtype="<f4").view("<u4")


def _uv_location(source: str, language: str) -> int:
    # All HLSL and Slang probes declare a single TEXCOORD0. DXC
    # and slangc give that input location 0. CrossTL spells the same
    # semantic at 5 on location-based targets (stage_io_semantic_locations).
    # Choose the expected location from the contract, never the output.
    if source in ("hlsl", "slang") and language not in ("hlsl", "slang"):
        return 5
    return 0


def entry(text: str, name: str, uv_location: int = 0) -> str:
    """Reject added descriptors and changed stage interfaces before creating a pipeline."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) %\S+ "([^"]+)"(.*)$', text, re.M)
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\S+ (\S+)", text, re.M)
    if len(entries) != 1 or entries[0][0] != "Fragment" or modes != ["OriginUpperLeft"]:
        raise InterfaceChanged("Expected one upper-left fragment entry")
    _, symbol, slots = entries[0]

    # Naga preserves offsets on local structures and DXC can mark the
    # FrontFacing built-in flat. Neither changes the interpolated UV input.
    decorations = re.findall(r"^\s*OpDecorate (%\S+) (\S+)(.*)$", text, re.M)
    location = {}
    interpolation = {}
    for key, kind, value in decorations:
        if kind in ("Location", "BuiltIn"):
            if key in location:
                raise InterfaceChanged("Duplicate fragment interface decoration")
            location[key] = kind, value.strip()
        elif kind in _INTERPOLATION.values() and key not in interpolation:
            interpolation[key] = kind
        else:
            raise InterfaceChanged(f"Unexpected fragment decoration {kind}")
    if re.search(
        r"^\s*Op(?:MemberDecorate %\S+ \d+ (?!Offset )|DecorateId|GroupDecorate|GroupMemberDecorate)",
        text,
        re.M,
    ):
        raise InterfaceChanged("Unexpected fragment layout or interpolation")
    definitions = {}
    for line in text.splitlines():
        match = lowering.DEFINITION.match(line)
        if match:
            definitions[match[1]] = (match[2], match[3].split())
    attributes = []
    for key, (op, words) in definitions.items():
        if op != "OpVariable" or words[1] in ("Private", "Function"):
            continue
        pointer, kind = words[:2]
        if (
            kind not in ("Input", "Output")
            or key not in slots.split()
            or key not in location
        ):
            raise InterfaceChanged("Expected only located fragment inputs and outputs")
        opcode, args = definitions[pointer]
        if opcode != "OpTypePointer" or args[0] != kind:
            raise InterfaceChanged("Expected a fragment interface pointer")
        opcode, args = definitions[args[1]]
        if opcode == "OpTypeBool":
            width = 0
        elif (
            location[key] == ("BuiltIn", "PrimitiveId")
            and opcode == "OpTypeInt"
            and args in (["32", "0"], ["32", "1"])
        ):
            width = 1
        elif opcode == "OpTypeVector" and definitions[args[0]] == (
            "OpTypeFloat",
            ["32"],
        ):
            width = int(args[1])
        else:
            raise InterfaceChanged("Unexpected fragment interface type")
        if location[key] == ("BuiltIn", "PrimitiveId"):
            if interpolation.pop(key, None) != "Flat":
                raise InterfaceChanged("Expected flat primitive ID")
        elif kind == "Input" and location[key][0] == "Location":
            if interpolation.pop(key, None) != _INTERPOLATION.get(name):
                raise InterfaceChanged(f"Expected {name} fragment UV interpolation")
        elif (
            location[key] == ("BuiltIn", "FrontFacing")
            and interpolation.get(key) == "Flat"
        ):
            del interpolation[key]
        attributes.append((kind, *location[key], width))
    if interpolation:
        raise InterfaceChanged("Unexpected interpolation on another fragment variable")
    wanted = [
        ("Input", "Location", str(uv_location), 2),
        ("Output", "Location", "0", 4),
    ]
    if name == "front-facing":
        wanted.append(("Input", "BuiltIn", "FrontFacing", 0))
    if name == "primitive-id":
        wanted.append(("Input", "BuiltIn", "PrimitiveId", 1))
    if name == "fragment-coordinate":
        wanted.append(("Input", "BuiltIn", "FragCoord", 4))
    if name == "multiple-render-targets":
        wanted.append(("Output", "Location", "1", 4))
    if sorted(attributes) != sorted(wanted):
        raise InterfaceChanged(f"Expected {wanted}, found {attributes}")
    return symbol


def _vertex(root: Path, location: int, variable_w: bool):
    """Build the common vertex stage once, then validate the exact binary passed to Vulkan."""
    from tests.conformance import vulkan_draw

    stem = f"tiles-{location}-{'varying' if variable_w else 'fixed'}"
    source, binary = root / f"{stem}.vert", root / f"{stem}.spv"
    source.write_text(vulkan_draw.vertex(location, variable_w=variable_w))
    for tool, args in (
        ("glslangValidator", ["-V", source, "-o", binary]),
        ("spirv-val", [binary]),
    ):
        command = validators.command(tool)
        if not command:
            return None, f"the vertex fixture requires {tool}"
        verdict = validators.run(
            [*command, "--target-env", validators.SPIRV_ENVIRONMENT, *args], str(root)
        )
        if not verdict.accepted:
            return None, f"the vertex fixture failed {tool}\n{verdict.log[:400]}"
    return binary, ""


def _lower(language: str, source: str, profile: str):
    if language == "spirv":
        return source, ""
    if not lowering.can_lower(language):
        return "", f"the {language} compiler or spirv-dis is unavailable"
    symbol = "main"
    if language == "hlsl":
        symbol = validators.hlsl_entry(source, "fragment")
    elif language == "slang":
        symbol = validators.slang_entry(source, "fragment")
    return lowering.lower(
        language,
        source,
        symbol,
        stage="fragment",
        debug=False,
        keep_bindings=True,
        rust_profile=profile,
    )


def _supported_module(assembly: str, profile: str, name: str = "fragment") -> bool:
    """Require only the exact capabilities and extensions the worker enables."""
    capabilities = set(re.findall(r"^\s*OpCapability (\w+)", assembly, re.M))
    extensions = set(re.findall(r'^\s*OpExtension "([^"]+)"', assembly, re.M))
    required = {"Shader"}
    if name == "primitive-id":
        required.add("Geometry")
    if profile:
        if profile != rustgpu.FRAGMENT_PROFILES.get(name):
            return False
        required.add("VulkanMemoryModel")
        return capabilities == required and extensions == {
            "SPV_KHR_vulkan_memory_model"
        }
    return capabilities == required and not extensions


def _module(
    folder: Path, language: str, source: str, name: str, uv_location: int, profile: str
):
    """Only validated, reflected SPIR-V without host resource requirements can be drawn."""
    from tests.conformance import validators as checks
    from tests.conformance.interface import InterfaceChanged

    if language in ("hlsl", "slang"):
        # With a single varying DXC can also number TEXCOORD1 as 0.
        # Check the template semantic before relying on its Vulkan location.
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
        uv = re.findall(r"\bFLOAT2\s+\w+\s*:\s*(\w+)", code.upper())
        if uv not in (["TEXCOORD"], ["TEXCOORD0"]):
            return None, {
                "outcome": "interface-changed",
                "message": "Expected one TEXCOORD0 input",
            }
    text, reason = _lower(language, source, profile)
    if not text:
        return None, {"outcome": "unavailable", "message": reason}
    folder.mkdir()
    path = folder / "fragment.spvasm"
    binary = folder / "fragment.spv"
    path.write_text(text)
    results, _ = checks.validate(
        path, "spirv", binary, "main", environment=validators.spirv_environment([text])
    )
    if results[-1].status != "accepted":
        status = results[-1].status
        return None, {
            "outcome": "invalid" if status == "rejected" else status,
            "validation": [result.to_json() for result in results],
        }
    # Inspect the same binary as the driver. In particular an assembly probe
    # may use symbolic IDs, comments or arbitrary instruction whitespace.
    module = folder / "checked.spvasm"
    dis = validators.command("spirv-dis")
    if not dis:
        return None, {"outcome": "unavailable", "message": "needs spirv-dis"}
    verdict = validators.run([*dis, "--raw-id", binary, "-o", module], str(folder))
    if not verdict.accepted or not module.is_file():
        return None, {"outcome": "harness-error", "message": verdict.log}
    assembly = module.read_text()
    # A missing primitive input can remove the Geometry capability too.
    # Diagnose the actual layout change before checking device requirements.
    try:
        symbol = entry(assembly, name, uv_location)
    except InterfaceChanged as error:
        return None, {"outcome": "interface-changed", "message": str(error)}
    if not _supported_module(assembly, profile, name):
        return None, {
            "outcome": "unavailable",
            "message": (
                "fragment draw needs additional Vulkan capabilities or extensions"
            ),
        }
    return (binary, symbol), {}


def _readback(job, record, key, outputs, name, runtime):
    import numpy as np

    if record["status"] != "executed":
        return dict(outcome=record["status"], execution=record)
    if record.get("runtime") != runtime.id or runtime.expect not in record.get(
        "device", ""
    ):
        return dict(outcome="harness-error", message="wrong Vulkan device")
    path = job.parent / "pixels.bin"
    data = path.read_bytes() if path.is_file() else b""
    inputs = expected(name)
    if len(data) != inputs.nbytes:
        return dict(outcome="harness-error", message="incomplete fragment readback")
    words = np.frombuffer(data, "<u4")
    outputs[key] = words
    if key.endswith("-native") and not np.array_equal(words, inputs):
        i = int(np.flatnonzero(words != inputs)[0])
        target, pixel = divmod(i // 4, 16)
        reason = (
            f"color {target} pixel ({pixel%4}, {pixel//4}) component {i%4}: "
            f"expected {inputs[i]:#010x}, observed {words[i]:#010x}"
        )
        return dict(
            outcome="diverged",
            numericalMatch=False,
            comparison={"reason": reason},
            execution=record,
        )
    return dict(outcome="preserved", execution=record)


def run(items, selection, root: Path):
    """Return separate draw records. Only immutable compiled modules may be reused."""
    from tests.conformance import runner, runtimes, vulkan_draw

    def unavailable(reason):
        return {}, "", {i: reason for i, _ in items}

    if selection != "available" and not any(
        s.startswith("vulkan-") for s in selection.split(",")
    ):
        return unavailable(NOT_SELECTED)
    available = [
        (runtime, device)
        for runtime, device in runner.select_runtimes(selection, ["spirv"])["spirv"]
        if device.available
    ]
    if not available:
        return unavailable("no Vulkan device for fragment comparisons")
    runtime, device = available[0]
    root.mkdir()
    vertices = {}
    modules, jobs, records, outputs = {}, {}, {}, {}
    for i, row in items:
        name = row.feature.name
        source = row.feature.language
        for side, language, text in zip(
            ("native", "translated"), (source, row.into or source), row.sources
        ):
            label = f"{i:05d}-{side}"
            location = _uv_location(source, language)
            fixture = (location, name == "noperspective-interpolation")
            if fixture not in vertices:
                vertices[fixture] = _vertex(root, *fixture)
            vertex, reason = vertices[fixture]
            profile = row.rust_profile if language == "rust" else ""
            key = (language, text, name, location, profile)
            if not vertex:
                module, problem = None, {"outcome": "unavailable", "message": reason}
            else:
                if key not in modules:
                    modules[key] = _module(root / f"module-{len(modules)}", *key)
                module, problem = modules[key]
            records[label] = {
                "runtime": runtime.id,
                "outcome": "harness-error",
                **problem,
            }
            if module is None:
                if side == "native":
                    records[f"{i:05d}-translated"] = {"outcome": "unavailable"}
                    break
                continue
            binary, symbol = module
            job = vulkan_draw.stage(
                root / label,
                runtime,
                vertex,
                binary,
                symbol,
                2 if name == "multiple-render-targets" else 1,
                vulkan_memory_model=profile in rustgpu.FRAGMENT_FLAGS,
                geometry_shader=name == "primitive-id",
            )
            jobs[job] = (label, name)
    if jobs:
        for path, result in zip(jobs, runtimes.execute(device, list(jobs), root)):
            label, name = jobs[path]
            records[label].update(
                _readback(path, result, label, outputs, name, runtime)
            )
    found = {
        i: (records[f"{i:05d}-native"], records[f"{i:05d}-translated"], outputs)
        for i, _ in items
    }
    return found, runtime.id, {}
