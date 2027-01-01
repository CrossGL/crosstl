"""Compare raw OpenGL ES graphics probes with the corresponding Vulkan draws."""

from __future__ import annotations

import ctypes
import re
from contextlib import ExitStack
from dataclasses import replace
from functools import cache

from . import (
    gles_compute,
    gles_control_pairs,
    gles_draw,
    gles_evaluation_pairs,
    gles_fragments,
    gles_geometry_pairs,
    gles_qualifiers,
    gles_vertex_pairs,
    gles_views,
    rustgpu,
    vulkan_draws,
    vulkan_geometry,
    vulkan_strip_feedback,
    vulkan_tessellation,
    vulkan_vertices,
)
from .model import PAIR, Feature

_FEEDBACK = {
    name: module
    for module in (
        gles_vertex_pairs,
        gles_geometry_pairs,
        gles_evaluation_pairs,
        gles_control_pairs,
    )
    for name in module.GROUPS
}
_VIEWPORT = "viewport-index"
_ES = gles_compute.RUNTIME
_VK = "vulkan-lavapipe"
DEVICES = (_ES, _VK)
_PARTNERS = {"glsl", "spirv", "hlsl", "slang", "rust"}
TO_VULKAN = "-to-".join(DEVICES)
NOT_SELECTED = "mixed graphics comparisons require both Vulkan and OpenGL ES"
_RUNTIMES = {"-to-".join(ids): ",".join(ids) for ids in (DEVICES, DEVICES[::-1])}


def expand(selection):
    return ",".join(_RUNTIMES.get(key, key) for key in selection.split(","))


def label(row):
    if row.feature.name == _VIEWPORT:
        return "indexed viewports"
    return f"{_FEEDBACK[row.feature.name].STAGE} outputs"


def runtime(source, target, name, category):
    if name == _VIEWPORT:
        if category != "graphics":
            return ""
        partners = _PARTNERS
    elif (
        name in gles_control_pairs.GROUPS
        and category == gles_control_pairs.PROBES[name]
    ):
        partners = {"glsl", "spirv"}
        # Only these source hulls specify clockwise triangles, three control
        # points and POSITION. The ES source variants have a different ABI.
        if target == "gles" and name != gles_control_pairs.VERTICES:
            partners |= {"hlsl", "slang"}
    elif (
        name in gles_geometry_pairs.GROUPS
        and category == gles_geometry_pairs.PROBES[name]
    ):
        partners = _PARTNERS
    elif (
        name in gles_evaluation_pairs.GROUPS
        and category == gles_evaluation_pairs.PROBES[name]
    ):
        partners = _PARTNERS
        if name == vulkan_tessellation.PATCH_INPUT:
            partners = {"glsl", "spirv"}
            # The original domain programs take three points. The reverse
            # translation from ES declares a one-element OutputPatch.
            if target == "gles":
                partners |= {"hlsl", "slang"}
        elif name in {
            "tessellation-winding-cw",
            "tessellation-point-mode",
            *vulkan_tessellation.SPACING,
        }:
            partners = partners - {"hlsl", "slang"}
    elif name in gles_vertex_pairs.GROUPS and category == vulkan_vertices.PROBES[name]:
        partners = _PARTNERS | {"wgsl"}
        if name == "point-size":
            partners -= {"hlsl", "wgsl"}
        elif name == "invariant-position":
            partners -= {"hlsl", "slang"}
        elif name == "cull-distance":
            partners -= {"wgsl"}
    else:
        return ""
    if source == "gles" and target in partners:
        return TO_VULKAN
    if target == "gles" and source in partners:
        return "-to-".join(DEVICES[::-1])
    return ""


def _feature(language, name):
    feedback = _FEEDBACK.get(name)
    profile = rustgpu.DRAW_PROFILES[name] if language == "rust" else ""
    if vulkan_draws.slang_reference(language, name):
        profile = "hlsl"
    return Feature(
        language,
        feedback.PROBES[name] if feedback else "graphics",
        name,
        None,
        group=feedback.GROUPS[name] if feedback else "BuiltIn.ViewportIndex",
        stage=feedback.STAGE if feedback else "fragment",
        target=profile,
    )


def accepts(row, partner=None):
    feature = row.feature
    if (
        row.direction != PAIR
        or row.reference
        or (row.companion_sources and feature.name not in vulkan_geometry.STRIPS)
        or not runtime(feature.language, row.into, feature.name, feature.category)
    ):
        return False
    expected = _feature(row.into, feature.name)
    return (
        feature == _feature(feature.language, feature.name)
        and row.partner_target == expected.target
        and (partner is None or partner == expected)
    )


# Match vulkan_draw.vertex's two triangle pairs. Their clip-space X spans
# each local viewport. The UV still spans the full image. Unlike the direct
# ES test, indices 0 and 1 are drawn together into adjacent 2×4 rectangles.
_VERTEX = """#version 320 es
precision highp float;
const vec2 corners[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(0,1),
                               vec2(0,1), vec2(1,0), vec2(1,1));
void main() {
    vec2 p = corners[gl_VertexID % 6];
    if (gl_VertexID >= 6) p = p.yx;
    gl_Position = vec4(p * 2.0 - 1.0, -0.25, 1.0);
}
"""
_GEOMETRY = """#version 320 es
#extension GL_OES_viewport_array : require
precision highp float;
precision highp int;
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = UV_LOCATION) out vec2 uv;
void main() {
    int slot = gl_PrimitiveIDIn / 2;
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        gl_ViewportIndex = slot;
        uv = gl_Position.xy * 0.5 + 0.5;
        uv.x = (uv.x + float(slot)) * 0.5;
        EmitVertex();
    }
    EndPrimitive();
}
"""
_U, _I, _F, _PTR = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_void_p
_CLEAR = (-11, -12, -13, -14)


def _read(driver, source, location, output):
    import numpy as np

    gl = driver._gl
    frame = np.full((gles_draw.SIDE, gles_draw.SIDE, 4), np.nan, dtype="<f4")
    with ExitStack() as stack:
        gles_views.prepare(driver, stack, _VIEWPORT)
        gles_draw.prepare(driver, stack)
        for i in range(2):
            viewport = (1 + 2 * i, 1, 2, 4)
            gl("glViewportIndexedfOES", None, _U, _F, _F, _F, _F)(i, *viewport)
            actual = (_F * 4)()
            gl("glGetFloati_vOES", None, _U, _U, _PTR)(0x0BA2, i, actual)
            if tuple(actual) != viewport:
                raise RuntimeError(
                    "indexed ES viewport does not match the Vulkan rectangle"
                )
        geometry = _GEOMETRY.replace("UV_LOCATION", str(location))
        program = gles_draw.program(driver, stack, _VERTEX, source, geometry=geometry)
        if (
            gl("glGetFragDataLocation", _I, _U, ctypes.c_char_p)(
                program, output.encode()
            )
            != 0
        ):
            raise RuntimeError("expected active color at location 0")
        gl("glUseProgram", None, _U)(program)
        (color,) = gles_draw.targets(driver, stack, 1)
        gl("glClearBufferfv", None, _U, _I, _PTR)(0x1800, 0, (_F * 4)(*_CLEAR))
        gl("glDrawArrays", None, _U, _I, _I)(4, 0, 12)
        gl("glReadBuffer", None, _U)(color)
        gl("glReadPixels", None, _I, _I, _I, _I, _U, _U, _PTR)(
            0, 0, gles_draw.SIDE, gles_draw.SIDE, 0x1908, 0x1406, frame.ctypes.data
        )
        if gl("glGetError", _U)():
            raise RuntimeError("ES viewport readback failed")
    if gl("glGetError", _U)():
        raise RuntimeError("ES viewport cleanup failed")
    if not (np.all(frame[[0, -1]] == _CLEAR) and np.all(frame[:, [0, -1]] == _CLEAR)):
        raise RuntimeError("ES draw changed the clear border")
    return frame[1:-1, 1:-1].tobytes()


def capture(driver, api, job):
    """Read only the declared ES interface on the link worker's own context."""
    from . import linking

    version = driver.glGetString(linking._GL_VERSION) or b""
    if (
        api != "opengles"
        or driver.identity(api) != _ES
        or not version.startswith(b"OpenGL ES 3.2")
    ):
        return {"unrun": "requires OpenGL ES 3.2 on llvmpipe"}
    source = job["source"]
    name = job.get("name", _VIEWPORT)
    feedback = _FEEDBACK.get(name)
    if feedback is gles_evaluation_pairs:
        source, reason = feedback.select(source)
        if reason:
            return {"unrun": reason}
    if name != _VIEWPORT:
        check = (
            {"hull": job.get("hull", False)} if feedback is gles_control_pairs else {}
        )
        if not feedback or not feedback.shape(source, name, **check):
            stage = feedback.STAGE if feedback else "graphics"
            return {"unrun": f"unverified ES {stage} interface"}
    else:
        location = job["location"]
        output = _viewport(source, location)
        if not output:
            return {"unrun": "unverified ES viewport interface"}
    linked = driver.link(
        linking.SHADER_TYPES[feedback.STAGE if feedback else "fragment"], source
    )
    if linked["status"] != "linked":
        return {"unrun": linking._said(linked)}
    try:
        if feedback is gles_control_pairs:
            data = feedback.read(
                driver,
                source,
                name,
                input_points=job.get("input_points"),
                clockwise=job.get("hull", False),
            )
        elif feedback:
            data = feedback.read(driver, source, name)
        else:
            data = _read(driver, source, location, output)
    except (RuntimeError, ValueError) as error:
        return {"unrun": str(error)}
    return {
        "device": _ES,
        "context": version.decode(errors="replace"),
        "pixels": data.hex(),
    }


def _viewport(source, location):
    expected = f"layout(location = {location}) in vec2 uv;"
    # Normalize the location only for the direct host's layout check.
    # Link the original bytes and bind the expected TEXCOORD0 location.
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    outputs = gles_fragments._OUTPUT.findall(code)
    if (
        len(outputs) != 1
        or code.count("#") != 2
        or re.findall(r"\bgl_\w+", code) != ["gl_ViewportIndex"]
        or location not in (0, 5)
        or expected not in code
        or code.count("#extension GL_OES_viewport_array : require") != 1
        or not gles_fragments._shape(
            code.replace(expected, "layout(location = 0) in vec2 uv;"), _VIEWPORT
        )
    ):
        return None
    return outputs[0][1]


def _hull(row):
    return row.feature.name in gles_control_pairs.GROUPS and row.feature.language in {
        "hlsl",
        "slang",
    }


def _vulkan(items, root, input_points, visible=()):
    from tests.conformance import runtimes, vulkan_draw
    from tests.conformance import vulkan_geometry as scene
    from tests.conformance import vulkan_patches

    runtime = runtimes.RUNTIMES[_VK]
    device = runtimes.provision(runtime)
    if not device.available:
        return {i: {"unrun": device.reason} for i, _ in items}
    root.mkdir()

    @cache
    def viewport():
        return vulkan_draws._vertex(root, 0, _VIEWPORT)

    @cache
    def points(topology):
        return vulkan_draws._fixture(root / f"{topology}.vert", scene.vertex(topology))

    @cache
    def strip_vertex(name):
        from tests.conformance import vulkan_strips

        return vulkan_draws._fixture(
            root / f"{name}.vert",
            vulkan_strips.vertex(triangle=vulkan_geometry.STRIPS[name][1] == 3),
        )

    @cache
    def strip_reader():
        from tests.conformance import vulkan_strips

        return vulkan_draws._fixture(root / "strip-reader.frag", vulkan_strips.FRAGMENT)

    @cache
    def point_reader():
        return vulkan_draws._fixture(root / "point-reader.frag", scene.FRAGMENT)

    @cache
    def patch(filename, text):
        return vulkan_draws._fixture(root / filename, text)

    @cache
    def geometry(count, extra):
        return vulkan_draws._fixture(
            root / f"capture-{count}-{extra}.geom",
            vulkan_draw.capture_geometry(block_members=count, extra=extra),
        )

    @cache
    def fragment(extra):
        return vulkan_draws._fixture(
            root / f"output-{extra}.frag",
            (
                vulkan_draw.CAPTURE_EXTRA_FRAGMENT
                if extra
                else vulkan_draw.CAPTURE_FRAGMENT
            ),
        )

    jobs, records, feedback_records = {}, {}, {}
    for i, row in items:
        name = row.feature.name
        origin = row.feature.language
        index = int(origin == "gles")
        language = row.into if index else origin
        profile = row.rust_profile if language == "rust" else ""
        if vulkan_draws.slang_reference(language, name):
            profile = row.feature.target
        module, problem = vulkan_draws._module(
            root / f"module-{i}",
            language,
            row.sources[index],
            name,
            0,
            profile,
            origin,
            input_points=input_points,
        )
        if not module:
            records[i] = {
                "unrun": "\n".join(
                    filter(None, (problem["outcome"], problem.get("message")))
                )
            }
            continue
        capture = evaluation = None
        topology = vulkan_geometry.TOPOLOGIES.get(name)
        route = topology or name
        if name == _VIEWPORT:
            vertex, reason = viewport()
            pixel = module.binary
        elif name in gles_control_pairs.GROUPS:
            extra = name == gles_control_pairs.EXTRA
            clockwise = _hull(row)
            stages = []
            for filename, text in (
                ("patch.vert", vulkan_patches.VERTEX),
                (
                    f"observer-{extra}-{clockwise}.tese",
                    vulkan_patches.evaluation(
                        patch_output=extra,
                        clockwise=clockwise,
                        patch_first=extra and clockwise,
                    ),
                ),
                ("control-reader.geom", vulkan_patches.reader(4)),
            ):
                binary, reason = patch(filename, text)
                if not binary:
                    break
                stages.append(binary)
            if len(stages) != 3:
                records[i] = {"unrun": reason}
                continue
            vertex, observer, reader = stages
            domain = "control-32" if input_points == 32 else "control"
            evaluation = (module.binary, observer, reader)
            pixel, reason = fragment(False)
        elif name in gles_evaluation_pairs.GROUPS:
            domain = vulkan_tessellation.domain(name)
            hull = language in {"hlsl", "slang"} or domain == "isolines"
            points_only = name == "tessellation-point-mode"
            fractional = name in vulkan_tessellation.SPACING
            patch_input = name == vulkan_tessellation.PATCH_INPUT
            count = module.block_members
            stages = []
            for filename, text in (
                ("patch.vert", vulkan_patches.VERTEX),
                (
                    f"control-{domain}-{hull}-{patch_input}-{fractional}.tesc",
                    vulkan_patches.control(
                        hull_modes=hull,
                        patch_input=patch_input,
                        domain=domain,
                        single_first=domain == "isolines",
                        fractional=fractional,
                    ),
                ),
                (
                    f"reader-{domain}-{count}-{points_only}-{fractional}.geom",
                    vulkan_patches.reader(
                        count, domain=domain, points=points_only, fractional=fractional
                    ),
                ),
            ):
                binary, reason = patch(filename, text)
                if not binary:
                    break
                stages.append(binary)
            if len(stages) != 3:
                records[i] = {"unrun": reason}
                continue
            vertex, control, reader = stages
            evaluation = (control, module.binary, reader)
            pixel, reason = fragment(False)
        elif name in vulkan_geometry.STRIPS:
            vertex, reason = strip_vertex(name)
            if not vertex:
                records[i] = {"unrun": reason}
                continue
            pixel, reason = strip_reader()
        elif topology:
            vertex, reason = points(topology)
            if not vertex:
                records[i] = {"unrun": reason}
                continue
            pixel, reason = point_reader()
        else:
            vertex = module.binary
            extra = name if name in vulkan_vertices.EXTRA else ""
            route = vulkan_vertices.route(name)
            capture, reason = geometry(module.block_members, extra)
            if not capture:
                records[i] = {"unrun": reason}
                continue
            pixel, reason = fragment(bool(extra))
        if not vertex or not pixel:
            records[i] = {"unrun": reason}
            continue
        path = vulkan_draw.stage(
            root / f"draw-{i}",
            runtime,
            vertex,
            pixel,
            module.symbol,
            1,
            vulkan_memory_model=profile in rustgpu.DRAW_FLAGS,
            geometry_shader=module.geometry and not topology,
            geometry=module.binary if topology else None,
            evaluation=evaluation,
            route=domain if evaluation else route,
            draw_parameters=module.parameters,
            capture=capture,
        )
        jobs[path] = (i, name, _hull(row), False)
        if name in vulkan_geometry.STRIPS and i not in visible:
            # Keep the original raster draw. Only the additional pass uses
            # transform feedback declarations on the same geometry code.
            observed, reason = vulkan_strip_feedback.capture(module)
            if observed is None:
                feedback_records[i] = {"unrun": reason}
                continue
            path = vulkan_draw.stage(
                root / f"feedback-{i}",
                runtime,
                vertex,
                pixel,
                observed.symbol,
                1,
                vulkan_memory_model=profile in rustgpu.DRAW_FLAGS,
                geometry=observed.binary,
                route="feedback",
            )
            jobs[path] = (i, name, False, True)
    if jobs:
        for path, event in zip(
            jobs, runtimes.execute(device, list(jobs), root), strict=True
        ):
            i, name, clockwise, feedback = jobs[path]
            store = feedback_records if feedback else records
            words = {}
            label = f"{i:05d}-{name}"
            if feedback:
                label = "feedback-" + label
            elif i in visible:
                label = "visible-" + label
            observed = vulkan_draws._readback(
                path,
                event,
                label,
                words,
                name,
                runtime,
                clockwise=clockwise,
                input_points=input_points,
                single_first=name == vulkan_tessellation.ISOLINES,
            )
            if observed["outcome"] == "preserved":
                store[i] = {
                    "device": _VK,
                    "context": event["device"],
                    "pixels": words[label].tobytes().hex(),
                }
            else:
                store[i] = {
                    "unrun": "\n".join(
                        filter(
                            None,
                            (
                                observed["outcome"],
                                observed.get("message") or event.get("message"),
                            ),
                        )
                    )
                }
    for i, capture in feedback_records.items():
        records[i]["feedback"] = capture
    return records


def _readback(
    row, role, device, record, runtime, input_points, *, visible=False, feedback=False
):
    import numpy as np

    from . import execution

    name = row.feature.name
    if device == _ES and name in gles_control_pairs.GROUPS:
        expected = gles_control_pairs.expected(
            name, input_points=input_points, clockwise=_hull(row)
        )
    elif device == _ES and name != _VIEWPORT:
        reader = _FEEDBACK[name]
        expected = (
            reader.expected(name, visible=True) if visible else reader.expected(name)
        )
    else:
        expected = vulkan_draws.expected(
            name,
            clockwise=_hull(row),
            input_points=input_points,
            single_first=name == vulkan_tessellation.ISOLINES,
            visible=visible,
            feedback=feedback,
        )
    pixels = record.get("pixels", "")
    if (
        record.get("unrun")
        or record.get("device") != device
        or not record.get("context")
        or not isinstance(pixels, str)
        or len(pixels) != 2 * expected.nbytes
        or not re.fullmatch(r"[0-9a-f]+", pixels)
    ):
        reason = record.get("unrun") or f"missing {name} readback"
        if visible:
            reason = "visible strip: " + reason
        elif feedback:
            reason = "strip feedback: " + reason
        return replace(
            row, unrun=f"on {runtime}, {role} did not run on {device}\n{reason}"
        )
    if device == _ES and name == "invariant-position":
        native = row.feature.language == "gles"
        issue = gles_qualifiers.check(row.sources[int(not native)], name, native=native)
        if issue:
            if "unrun" in issue:
                return replace(row, unrun=f"on {runtime}, {issue['unrun']}")
            return replace(
                row,
                outcome="wrong",
                runtime=runtime,
                detail=f"on {runtime}, the translation {issue['wrong']}",
            )
    words = np.frombuffer(bytes.fromhex(pixels), dtype="<u4")
    changed = np.flatnonzero(words != expected)
    if len(changed):
        i = int(changed[0])
        fault = f"{len(changed)} output words differ. The first, word {i}, expected {expected[i]:#010x}, observed {words[i]:#010x}"
        if visible:
            fault = "visible strip: " + fault
        elif feedback:
            fault = "strip feedback: " + fault
        if role == "its native probe":
            return replace(
                row,
                unrun=f"on {runtime}, its native probe diverged from the expected output\n{device}: {fault}",
            )
        return replace(
            row,
            outcome="wrong",
            runtime=runtime,
            detail=f"on {runtime}, the translation {execution.DIVERGED}\n{fault}",
        )


def _compare(row, es, vk, *, input_points=3):
    records = ((_ES, es), (_VK, vk))
    if row.into == "gles":
        records = records[::-1]
    runtime = "-to-".join(key for key, _ in records)
    name = row.feature.name
    for role, (device, record) in zip(("its native probe", "the translation"), records):
        result = _readback(row, role, device, record, runtime, input_points)
        if result and result.unrun:
            return result
        if name in vulkan_geometry.STRIPS:
            checks = [("visible", "visible strip")]
            if device == _VK:
                checks.append(("feedback", "strip feedback"))
            for key, description in checks:
                control = record.get(key, {})
                if not isinstance(control, dict) or (
                    control.get("context") and control["context"] != record["context"]
                ):
                    return replace(
                        row,
                        unrun=f"on {runtime}, {role} used a different device for its {description}",
                    )
                issue = _readback(
                    row,
                    role,
                    device,
                    control,
                    runtime,
                    input_points,
                    visible=key == "visible",
                    feedback=key == "feedback",
                )
                # A target mismatch is only a measurement when all required
                # reads ran on that device. Keep the first differing word.
                if issue and issue.unrun:
                    return issue
                result = result or issue
        if result:
            return result
    if name == _VIEWPORT:
        detail = "indexed viewports 0 and 1"
    elif name in vulkan_geometry.STRIPS:
        detail = "four collapsed and four visible strips"
    elif name == vulkan_geometry.INSTANCED:
        detail = "two emitted points at each of four inputs"
    elif name in gles_geometry_pairs.GROUPS:
        detail = "four emitted points"
    elif name == vulkan_tessellation.ISOLINES:
        detail = "four isoline patches with one, two, two and two lines"
    elif name == vulkan_tessellation.QUADS:
        detail = "four quad patches"
    elif name in vulkan_tessellation.SPACING:
        detail = (
            "two six-triangle patches"
            if name == vulkan_tessellation.EVEN
            else "two seven-triangle patches"
        )
    elif name in gles_evaluation_pairs.GROUPS or name in gles_control_pairs.GROUPS:
        detail = "four triangle patches"
    else:
        detail = "four pre-rasterization vertices"
    note = f"{records[0][1]['context']} to {records[1][1]['context']}, {detail}"
    return replace(
        row,
        runtime=runtime,
        detail="\n".join(filter(None, (row.detail if row.linked else "", note))),
    )


def _draw(items, root, input_points):
    from . import linking

    # Schedule both shaders in the same link worker and Vulkan batch. Assign
    # the extra draws fresh indices without adding any measurement rows.
    ready = []
    companions = []
    for i, row in items:
        if row.feature.name in vulkan_geometry.STRIPS:
            pair = row.companion_sources
            if len(pair) != 2 or not all(
                isinstance(s, str) and s.strip() for s in pair
            ):
                yield i, replace(row, unrun="Missing visible strip control")
                continue
            companions.append((i, replace(row, sources=pair)))
        ready.append((i, row))
    if not ready:
        return
    start = max(i for i, _ in ready) + 1
    controls = {i: key for key, (i, _) in enumerate(companions, start)}
    active = ready + [(controls[i], row) for i, row in companions]
    jobs = [
        dict(
            id=i,
            es_vulkan=True,
            hull=_hull(row),
            input_points=input_points,
            name=row.feature.name,
            source=row.sources[int(row.into == "gles")],
            location=vulkan_draws._uv_location(row.feature.language, "gles"),
        )
        for i, row in active
    ]
    es, context = linking._link_chunk("opengles", jobs, root / "es")
    if context != _ES:
        for i, row in ready:
            yield i, replace(row, unrun=f"missing {_ES} context for {label(row)}")
        return
    vk = _vulkan(active, root / "vk", input_points, set(controls.values()))
    for original, visible in controls.items():
        for records in (es, vk):
            if original in records:
                records[original]["visible"] = records.get(visible, {})
    for i, row in ready:
        yield i, _compare(row, es.get(i, {}), vk.get(i, {}), input_points=input_points)


def _both_widths(ordinary, wide):
    checks = ((ordinary, 3), (wide, 32))
    # Do not let the other draw mask an unavailable device or bad reference.
    for result, width in checks:
        if not result.runtime:
            return replace(result, unrun=f"{result.unrun}\nInput patch width {width}")
    for result, width in checks:
        if result.outcome != "supported":
            return replace(result, detail=f"{result.detail}\nInput patch width {width}")
    return replace(ordinary, detail=ordinary.detail + " at input widths 3 and 32")


def run(items, root):
    # Keeping three output points while changing input patch width exposes
    # a fixed width of either 3 or 32. Both native references must agree.
    items = list(items)
    counts = [
        (i, row) for i, row in items if row.feature.name == gles_control_pairs.VERTICES
    ]
    wider = dict(_draw(counts, root / "wide", 32)) if counts else {}
    for i, ordinary in _draw(items, root, 3):
        if ordinary.feature.name != gles_control_pairs.VERTICES:
            yield i, ordinary
        else:
            yield i, _both_widths(ordinary, wider[i])
