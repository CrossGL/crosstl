"""Draws with the shaders of a program that CrossTL translated, to see which values arrive in the fragment shader.

:func:`linked_pixels` translates a program, compiles its stages to SPIR-V with the target's compiler and draws one
triangle over a 4 x 4 image on the host's Vulkan driver. :func:`mesh_pixels` does so with a mesh shader.
"""

import re
import struct
import subprocess

import pytest

import crosstl
from tests.conformance import toolchains
from tests.kernel_value_helpers import vulkan_environment
from tests.mesh_primitive_links import primitive_link
from tests.mesh_workgroup_layout import mesh_workgroup_layout
from tests.test_translator.test_memory_pointers import _vulkan_runtime

STAGES = {"vertex": "vert", "geometry": "geom", "fragment": "frag"}
LINK_TARGETS = ("vulkan", "opengl", "directx", "slang", "wgsl", "metal")
_MESH_STAGES = {"mesh": "mesh", "fragment": "frag"}
_PROFILES = {
    "vertex": "vs_6_0",
    "geometry": "gs_6_0",
    "fragment": "ps_6_0",
    "mesh": "ms_6_5",
}
_ENTRIES = {
    "vertex": "VSMain",
    "geometry": "GSMain",
    "fragment": "PSMain",
    "mesh": "MSMain",
}


def _run(name, *arguments):
    tool = toolchains.tool(name)
    if not tool.available:
        pytest.skip(tool.reason)
    result = subprocess.run(
        [*map(str, tool.command), *map(str, arguments)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def translated(tmp_path, source, suffix, target):
    """``source`` in ``target``; the vertex indices of a D3D draw start at 0 here."""
    path = tmp_path / f"source{suffix}"
    path.write_text(source)
    options = {"zero_base_vertex": True} if suffix in (".hlsl", ".slang") else {}
    # A Metal mesh function says at most how many threads the host starts.
    threads = re.search(r"max_total_threads_per_threadgroup\((\d+)\)", source)
    if suffix == ".metal" and threads:
        options = {"threadgroup_size": int(threads[1])}
    return crosstl.translate(
        str(path), target, format_output=False, source_options=options
    )


def _one_stage(assembly, stage):
    """``assembly`` with the entry point of ``stage`` only, called ``main``."""
    lines, kept = assembly.split("\n"), []
    entry = re.compile(r'\s*OpEntryPoint (\w+) (%\S+) "[^"]*"(.*)')
    others = {
        found[2]
        for found in map(entry.match, lines)
        if found and found[1] != ("MeshEXT" if stage == "mesh" else stage.capitalize())
    }
    for line in lines:
        words = line.split()
        if words[:1] == ["OpExecutionMode"] and words[1] in others:
            continue
        found = entry.match(line)
        if found and found[2] in others:
            continue
        if found:
            line = f'OpEntryPoint {found[1]} {found[2]} "main"{found[3]}'
        kept.append(line)
    return "\n".join(kept)


def _spirv(tmp_path, code, target, stage, with_mesh=False):
    """The path of ``code``'s stage as SPIR-V, whose entry point is called ``main``.

    Mesh shaders need SPIR-V 1.4, which a program ``with_mesh`` has in all its stages.
    """
    version = "vulkan1.3" if with_mesh else "vulkan1.2"
    module, text = tmp_path / f"{stage}.spv", tmp_path / f"{stage}.spvasm"
    written = tmp_path / f"{stage}.{target}"
    if target == "opengl":
        code = code.replace("gl_VertexID", "gl_VertexIndex")
    written.write_text(code)
    if target == "vulkan":
        text.write_text(_one_stage(code, stage))
    elif target == "opengl":
        kind = _MESH_STAGES[stage] if with_mesh else STAGES[stage]
        environment = ("--target-env", version) if with_mesh else ()
        _run("glslangValidator", "-V", *environment, "-S", kind, written, "-o", module)
    elif target == "directx":
        profile, entry = _PROFILES[stage], _ENTRIES[stage]
        renamed = "-fspv-entrypoint-name=main"
        dxil = tmp_path / f"{stage}.dxil" if with_mesh else module
        _run("dxc", "-T", profile, "-E", entry, written, "-Fo", dxil)
        options = ["-spirv", renamed, "-T", profile, "-E", entry]
        if with_mesh:
            options.append(f"-fspv-target-env={version}")
        _run("dxc", *options, written, "-Fo", module)
    elif target == "slang":
        named = rf'\[shader\("{stage}"\)\](?:\s*\[[^\n]*\])*\s*\w+\s+(\w+)\s*\('
        entry = re.search(named, code)[1]
        arguments = ("-target", "spirv", "-entry", entry, "-stage", stage)
        _run("slangc", written, *arguments, "-o", module)
    elif with_mesh:
        # Keep the raw module for each entry. Selecting an entry after compilation
        # would leave the mesh stage's workgroup variables in the fragment module.
        # Naga's default Y flip also writes single components, which lavapipe 25.2 loses.
        raw = tmp_path / f"{stage}.naga.spv"
        _run(
            "naga",
            "--spirv-version",
            "1.4",
            "--keep-coordinate-space",
            "--entry-point",
            f"{stage}_main",
            written,
            raw,
        )
        _run("spirv-val", "--target-env", "spv1.4", raw)
        assembly = _run("spirv-dis", "--raw-id", raw)
        text.write_text(_one_stage(mesh_workgroup_layout(assembly), stage))
    else:
        _run("naga", written, module)
        text.write_text(_one_stage(_run("spirv-dis", "--raw-id", module), stage))
    naga_mesh = with_mesh and target == "wgsl"
    if text.exists():
        # Preserve Naga's SPIR-V version when renaming the entry to main.
        environment = "spv1.4" if naga_mesh else version
        _run("spirv-as", "--target-env", environment, text, "-o", module)
    if target == "vulkan" or naga_mesh:
        _run("spirv-val", "--target-env", version, module)
    return module


def _link_by_semantic(tmp_path, modules, *, destination=None):
    """Give the inputs of the second of DXC's shaders the locations of the outputs with the same semantics.

    Direct3D links by semantic, while DXC numbers the locations of its SPIR-V in the order of each shader.
    """
    texts, tables = [], []
    for module, side in zip(modules, ("out", "in")):
        text = _run("spirv-dis", "--raw-id", module)
        semantics = {
            found[1]: (found[2].upper(), int(found[3] or 0))
            for found in re.finditer(
                rf'OpName (%\S+) "{side}\.var\.([^"]+?)(\d*)"', text
            )
        }
        places = re.findall(r"OpDecorate (%\S+) Location (\d+)", text)
        tables.append(
            {
                semantics[each]: (each, int(at))
                for each, at in places
                if each in semantics
            }
        )
        texts.append(text)
    written, read = tables
    text = texts[1]
    for (name, index), (each, location) in read.items():
        # An array covers the indices after its own.
        first = max(at for other, at in written if other == name and at <= index)
        linked = written[name, first][1] + index - first
        old, new = (f"OpDecorate {each} Location {at}\n" for at in (location, linked))
        text = text.replace(old, new)
    path = tmp_path / "linked.spvasm"
    path.write_text(text)
    numbers = "--preserve-numeric-ids"
    _run(
        "spirv-as",
        numbers,
        "--target-env",
        "vulkan1.2",
        path,
        "-o",
        destination or modules[1],
    )


def _mesh_fragment(tmp_path, modules, target):
    """Link only shader models where the mesh determines primitive frequency.

    HLSL and Slang bind by semantic. Metal links user fields and takes
    primitive values without interpolation. Their fragment parameters alone
    need not say which mesh array supplied a value. Keep and validate the
    unlinked binaries too. Vulkan and WGSL supply their own qualifiers.
    """
    env = ("--target-env", "vulkan1.3")
    for module in modules:
        _run("spirv-val", *env, module)
    mesh, fragment = modules
    if target == "directx":
        fragment = tmp_path / "semantic.spv"
        _link_by_semantic(tmp_path, modules, destination=fragment)
        _run("spirv-val", *env, fragment)
    original = _run("spirv-dis", "--raw-id", fragment)
    linked = primitive_link(_run("spirv-dis", "--raw-id", mesh), original)
    if linked == original:
        return fragment
    source = tmp_path / "primitive.spvasm"
    source.write_text(linked)
    result = tmp_path / "primitive.spv"
    _run("spirv-as", "--preserve-numeric-ids", *env, source, "-o", result)
    _run("spirv-val", *env, result)
    return result


def _translations(tmp_path, sources, target):
    """The translations of ``sources`` by suffix, and the target they are in."""
    codes = {
        suffix: translated(tmp_path, source, suffix, target)
        for suffix, source in sources.items()
    }
    if target != "metal":
        return codes, target
    # No compiler for Metal here: read it again.
    again = {
        suffix: translated(tmp_path, code, ".metal", "vulkan")
        for suffix, code in codes.items()
    }
    return again, "vulkan"


def _draw_environment():
    """Use the selected ICD and runner with the same loader paths as the Vulkan probe."""
    environment = _vulkan_runtime()
    if environment is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    return vulkan_environment(environment)


def linked_pixels(tmp_path, sources, target):
    """The pixels that ``sources`` draw in ``target``: ``{".hlsl": program}``, or ``{".vert": ..., ".frag": ...}``.

    A program with a function ``GSMain`` draws points, of which that geometry shader makes triangles.
    """
    environment = _draw_environment()
    has_geometry = any("GSMain" in source for source in sources.values())
    codes, target = _translations(tmp_path, sources, target)
    whole = next(iter(codes.values()))
    modules = [
        _spirv(tmp_path, codes.get(f".{short}", whole), target, stage)
        for stage, short in STAGES.items()
        if stage != "geometry" or has_geometry
    ]
    if target == "directx":
        for pair in zip(modules, modules[1:]):
            _link_by_semantic(tmp_path, pair)
    image = tmp_path / "pixels.bin"
    vertex, *geometry, fragment = modules
    mode = "--capture-vertices" if geometry else "--draw"
    runner = environment["CROSSTL_CONFORMANCE_VKRUN"]
    result = subprocess.run(
        [runner, mode, vertex, fragment, "main", image, *geometry],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.stdout.startswith("ok"), result.stdout + result.stderr
    pixels = list(struct.iter_unpack("<4f", image.read_bytes()))
    # The capture draws the second row only, once for each of its pixels.
    return pixels[4:8] if geometry else pixels


def mesh_pixels(tmp_path, sources, target):
    """The pixels that the mesh and fragment shaders in ``sources`` draw in ``target``.

    ``sources`` is ``{suffix: program}`` or ``{".mesh": ..., ".frag": ...}``. One workgroup draws. The programs
    must not write single components of outputs, which lavapipe 25.2 loses.
    """
    environment = _draw_environment()
    model = target
    codes, target = _translations(tmp_path, sources, target)
    whole = next(iter(codes.values()))
    modules = [
        _spirv(tmp_path, codes.get(f".{short}", whole), target, stage, with_mesh=True)
        for stage, short in _MESH_STAGES.items()
    ]
    if model in ("directx", "slang", "metal"):
        modules[1] = _mesh_fragment(tmp_path, modules, model)
    image = tmp_path / "pixels.bin"
    runner = environment["CROSSTL_CONFORMANCE_VKRUN"]
    result = subprocess.run(
        [runner, "--draw-mesh", *modules, "main", image],
        env=environment,
        capture_output=True,
        text=True,
    )
    if result.stdout.startswith("unavailable"):
        pytest.skip(result.stdout.strip())
    assert result.stdout.startswith("ok"), result.stdout + result.stderr
    return list(struct.iter_unpack("<4f", image.read_bytes()))
