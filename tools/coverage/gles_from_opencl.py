"""Read the original OpenCL C kernel on PoCL and its GLSL ES translation on llvmpipe."""

from __future__ import annotations

import re
from dataclasses import replace

from . import (
    gles_compute,
    gles_opencl_atomics,
)
from . import gles_opencl_buffers as records
from . import gles_opencl_calls as calls
from . import gles_opencl_functions
from . import gles_opencl_ids as ids
from . import gles_opencl_images as images
from . import gles_opencl_shared as exchanges
from . import gles_opencl_squares as narrow
from . import gles_opencl_uniforms as uniforms
from . import opencl_atomics, opencl_compute, scalar_operators, webgl
from .model import PAIR, Feature

DEVICES = (opencl_compute.RUNTIME, gles_compute.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = "PoCL and the translated ES context were not both selected"


def supports(source, target):
    return source == "opencl" and target == "gles"


CONTROL = Feature(
    "opencl", "control-flow", "control-attribute", None, "OpLoopMerge OpSelectionMerge"
)


def _control_samples():
    """Exercise each loop bound and both selections with exact dyadic inputs."""
    import numpy as np

    from .execution import THREADS

    lane = np.arange(THREADS, dtype=np.int32)
    k = lane - 16
    f = ((lane * 13 % 64).astype(np.float32) - 32) * 0.25
    # 0+1+2+3, the low-three-bit trip count, threshold and parity.
    total = 6 + 8 * (k % 8) + 128 * (k >= 8) + np.where(k % 2, -512, 256)
    return [f, k], (total + f * 2048).astype(np.float32).view(np.uint32)


def _construct(feature):
    # The raw swizzle probes only read constant components.
    return (
        feature.stage == "compute"
        and feature.category in webgl._SCALARS
        and feature.name != "swizzle"
        and feature.name in webgl.scalar_results(feature.category)
        and not any(
            (
                feature.signature,
                feature.counterpart,
                feature.extension,
                feature.spelling,
                feature.crossgl,
                feature.target,
            )
        )
    )


RESOURCES = records.GROUPS | uniforms.GROUPS | images.GROUPS
COMPUTE = ids.NAMES | gles_opencl_atomics.CELLS | exchanges.LANE_PROBES | RESOURCES


def _known(feature):
    if feature.name == "swizzle":
        category = "type"
    elif feature.name in calls.GROUPS:
        category = calls.category(feature.name)
    else:
        category = "resource" if feature.name in RESOURCES else "compute"
    return feature.name in COMPUTE and feature == Feature(
        feature.language, category, feature.name, None, group=COMPUTE[feature.name]
    )


def compute_matches(feature, partner):
    return _known(feature) and partner == replace(feature, language=partner.language)


def original(row):
    template = row.direct
    return bool(
        template
        and template.feature == row.feature
        and template.source == row.sources[0]
    )


def compute_accepts(row):
    from .execution import THREADS

    return THREADS == 64 and _known(row.feature) and original(row)


def matches(feature, partner):
    if not supports(feature.language, partner.language):
        return False
    if feature == CONTROL:
        return partner == replace(CONTROL, language="gles")
    if feature.name in narrow.NAMES:
        return narrow.accepts(feature) and partner == replace(feature, language="gles")
    if feature.name in COMPUTE:
        return compute_matches(feature, partner)
    if feature.name in gles_opencl_atomics.OPERATIONS:
        return gles_opencl_atomics.matches(feature, partner)
    if feature.category == "function":
        return gles_opencl_functions.matches(feature, partner)
    return (
        feature.name == partner.name
        and feature.category == partner.category
        and _construct(feature)
        and _construct(partner)
    )


def _entry(source):
    """Inspect the signature separately. The device gets the whole program."""
    start = source.find("__kernel ")
    return source[start:] if start > 0 else source


def accepts(row):
    if not (
        row.direction == PAIR
        and supports(row.feature.language, row.into)
        and not (row.reference or row.partner_target)
        and len(row.sources) == 2
    ):
        return False
    if row.feature.name in COMPUTE:
        return compute_accepts(row)
    native = row.sources[0]
    if row.feature == CONTROL:
        return (
            original(row)
            and not row.storage_offset
            and _interface(native, CONTROL.name) is not None
        )
    if row.feature.name in narrow.NAMES:
        return (
            narrow.accepts(row.feature)
            and original(row)
            and not row.storage_offset
            and opencl_compute._interface(native) == (("iin",), "float")
            and _per_invocation(opencl_compute._KERNEL.fullmatch(native)[3])
        )
    if row.feature.name in gles_opencl_atomics.OPERATIONS:
        return gles_opencl_atomics.accepts(row.feature, native, opencl_compute._KERNEL)
    if not (_construct(row.feature) or gles_opencl_functions.accepts(row.feature)):
        return False
    if row.feature.category != "function":
        if not row.direct or row.direct.feature != row.feature:
            return False
        # Validate the extra wraparound stores as fixed per-invocation
        # blocks. Both workers still receive the original source.
        native = scalar_operators.block_stores(native, row.feature.name)
        # Only a standalone scalar kernel admits a different expression
        # for an independently checked readback. A program with a prelude
        # must keep every helper and constant, even if the entry alone fits.
        if not row.direct.source.startswith("__kernel "):
            if not original(row) or native.count("__kernel ") != 1:
                return False
            native = _entry(native)
    if row.feature.name in {"cross", "fract"}:
        return original(row) and _interface(native, row.feature.name) is not None
    layout = opencl_compute._interface(native)
    if row.feature.category == "function":
        if layout != gles_opencl_functions.layout(row.feature.name):
            return False
        body = opencl_compute._KERNEL.fullmatch(native)[3]
        if row.feature.name in gles_opencl_functions.TERNARY:
            return original(row) and gles_opencl_functions.ternary_bounded(body)
        return gles_opencl_functions.bounded(body)
    return bool(
        layout
        and layout[1] == "float"
        and layout[0] in (("iin",), ("fin",), ("fin", "iin"))
        and _per_invocation(opencl_compute._KERNEL.fullmatch(native)[3])
    )


def _per_invocation(body):
    # No dynamic storage indexing, second aliases or writes to the invocation index.
    if re.search(r"(?<!&)&\s*[( ]*\b(?:fin|iin|outp)\[", body):
        return False
    residue = re.sub(r"\b(?:fin|iin|outp)\[i\]", "", body)
    return not re.search(r"\b(?:fin|iin|outp|i)\b|#", residue)


def _interface(source, name, *, wide=False):
    if name in scalar_operators.FOUR_BLOCKS:
        return opencl_compute._interface(_entry(source), name=name)
    if name in uniforms.GROUPS:
        return uniforms.inputs(name), "float"
    if name in images.GROUPS:
        return ("fin",), "float"
    if name in records.GROUPS:
        layout = records.LAYOUTS[name]
        return layout.inputs, layout.output
    if name == CONTROL.name:
        layout = opencl_compute._interface(source)
        if (
            wide
            or layout != (("fin", "iin"), "float")
            or not source.startswith("__kernel ")
        ):
            return None
        kernel = opencl_compute._KERNEL.fullmatch(source)
        if kernel[1] != "probe":
            return None
        # Recognize only the two specific hints for the address check.
        # Compile the original source, including both pragmas, unchanged.
        body = kernel[3]
        for hint, loop in (
            ("unroll", "for (int k = 0; k < 4; k++) {"),
            ("unroll 1", "for (int j = 0; j < (iin[i] & 7); j++) {"),
        ):
            directive = f"    #pragma {hint}\n"
            if body.count(f"{directive}    {loop}\n") != 1:
                return None
            body = body.replace(directive, "", 1)
        return layout if _per_invocation(body) else None
    if name in exchanges.LANE_PROBES:
        return (exchanges.input_name(name, wide),), "float"
    if name in gles_opencl_atomics.CELLS:
        return ("iin",), "float"
    if name in ids.NAMES:
        return ("fin",), "float"
    if name in gles_opencl_atomics.OPERATIONS:
        return ("iin",), "int"
    if name == "fract":
        # Both the return value and the private out parameter reach storage.
        if wide or opencl_compute._interface(source) != gles_opencl_functions.layout(
            name
        ):
            return None
        body = opencl_compute._KERNEL.fullmatch(source)[3]
        if (
            body.count("&") == 1
            and "    float a1;\n    float r = fract(a0, &a1);\n" in body
            and gles_opencl_functions.bounded(body)
        ):
            return ("fin",), "vec2"
        return None
    if name == "cross":
        # The scalar host has no float4 output route. Verify this specific
        # probe before allocating the full four-word destination on ES.
        kernel = opencl_compute._KERNEL.fullmatch(source)
        if (
            not wide
            and kernel
            and kernel[2] == "__global float* fin, __global float4* outp"
            and gles_opencl_functions.cross_bounded(kernel[3], kernel=True)
        ):
            return gles_opencl_functions.layout(name)
        return None
    return opencl_compute._interface(_entry(source))


def _count(name):
    from .execution import THREADS

    if name in scalar_operators.FOUR_BLOCKS:
        return 4 * THREADS
    if name in uniforms.GROUPS:
        return uniforms.UPLOADS * THREADS
    if name in images.GROUPS:
        return len(images.expected(name))
    if name in records.GROUPS:
        return THREADS * records.LAYOUTS[name].words
    if name == "fract":
        return 2 * THREADS
    if name == "cross":
        return 4 * THREADS
    return 2 * THREADS if name in gles_opencl_atomics.OPERATIONS else THREADS


def _inputs(names, name, *, wide=False, from_es=False):
    import numpy as np

    from . import execution

    count = _count(name)
    if name in records.triples.NAMES:
        count = execution.THREADS * records.triples.width(name, from_es)
    initial = np.full(
        count + opencl_compute._GUARD_WORDS,
        execution._UNWRITTEN,
        dtype=np.uint32,
    )
    if name in gles_opencl_atomics.OPERATIONS:
        operand, old, _ = gles_opencl_atomics.samples(name)
        initial[: execution.THREADS] = old
        buffers = [operand]
    elif name in records.GROUPS:
        buffers, _ = records.samples(name)
    elif name == CONTROL.name:
        buffers, _ = _control_samples()
    elif name in narrow.NAMES:
        buffers = [narrow.samples(name)[0]]
    elif name in gles_opencl_functions.FUNCTIONS:
        buffers, _ = gles_opencl_functions.samples(name)
    elif name in gles_opencl_atomics.CELLS:
        buffers = [gles_opencl_atomics.cell_samples(name)[0]]
    elif name in exchanges.LANE_PROBES:
        buffers = [exchanges.samples(name, wide)[0]]
    elif name in ids.NAMES:
        buffers = [ids.samples(name, False)[0]]
    elif name == "short-circuit-logic":
        buffers = [execution.direct_inputs(name, n) for n in names]
    else:
        k = np.resize(np.arange(16, dtype=np.int32), execution.THREADS + execution.SPAN)
        f = (k * 5 % 16).astype(np.float32) * 0.5 - 3.75
        if name in {
            "bitwise-logic",
            "unsigned-comparison",
            "unsigned-division",
            "unsigned-shift",
            "integer-to-float",
            "signed-to-unsigned",
        }:
            scalar_operators.seed(name, k, execution.THREADS)
        buffers = [{"iin": k, "fin": f}[n] for n in names]
    return buffers, initial


def _expected(feature, values, *, wide=False):
    import numpy as np

    from . import execution

    if feature.name in images.GROUPS:
        return np.array_equal(images.expected(feature.name), values)
    if feature.name in uniforms.GROUPS:
        return np.array_equal(uniforms.samples(feature.name, False)[-1], values)
    if feature.name in records.GROUPS:
        return np.array_equal(records.samples(feature.name)[1], values)
    if feature.name in gles_opencl_atomics.CELLS:
        return np.array_equal(gles_opencl_atomics.cell_samples(feature.name)[1], values)
    if feature.name in exchanges.LANE_PROBES:
        return np.array_equal(exchanges.samples(feature.name, wide)[1], values)
    if feature.name in ids.NAMES:
        return np.array_equal(ids.samples(feature.name, wide)[1], values)
    if feature.name in gles_opencl_atomics.OPERATIONS:
        _, _, expected = gles_opencl_atomics.samples(feature.name)
        return np.array_equal(expected, values)
    if feature == CONTROL:
        return np.array_equal(_control_samples()[1], values)
    if feature.name in narrow.NAMES:
        return np.array_equal(narrow.samples(feature.name)[1], values)
    if feature.category == "function":
        _, expected = gles_opencl_functions.samples(feature.name)
        return np.array_equal(expected, values)
    if feature.name == "short-circuit-logic":
        return execution.short_circuit_writes("float", values)
    return np.array_equal(scalar_words(feature), values)


def scalar_words(feature):
    import numpy as np

    from . import execution

    if feature.name in scalar_operators.FOUR_BLOCKS or feature.name in (
        "unsigned-division",
        "unsigned-shift",
        "integer-to-float",
        "signed-to-unsigned",
    ):
        (samples,), _ = _inputs(("iin",), feature.name)
        return scalar_operators.expected(feature.name, samples, execution.THREADS)

    # The first component is the unprojected scalar output. Use the same
    # sixteen exact dyadic inputs as the independent construct definitions.
    samples = webgl.scalar_results(feature.category)[feature.name][::4]
    expected = np.resize(np.array(samples, np.float32), execution.THREADS)
    return expected.view(np.uint32)


def _uploads(name, buffers):
    # Unlike the ordinary multi-buffer probes, scalar smoothstep has
    # three dispatches of one input buffer at the same binding.
    if name == "smoothstep":
        return ([values] for values in buffers)
    return (buffers,)


def reference(queue, source, name, *, wide=False, template=None):
    """Inside the PoCL worker. _dispatch also verifies the inputs and guard words."""
    import numpy as np
    import pyopencl as cl

    try:
        if name in gles_opencl_atomics.OPERATIONS:
            opencl_atomics.check_layout(queue.context)
        if name in records.GROUPS and (
            wide or not records.kernel(source, name, native=True)
        ):
            return {"unrun": "unverified native OpenCL storage layout or indexing"}
        if name in exchanges.LANE_PROBES and not exchanges.safe(
            source, name, "opencl", wide, template, native=True
        ):
            if name in calls.GROUPS:
                return {"unrun": "unverified native OpenCL helper or stage"}
            return {"unrun": "unverified native OpenCL exchange"}
        if name in images.GROUPS:
            if wide or not images.kernel(source, name, native=True):
                return {"unrun": "unverified native OpenCL image layout or indexing"}
            if not images.available(queue.device, name):
                return {"unrun": f"device lacks OpenCL image support for {name}"}
            result = images.cl_launch(queue, source, name, native=True)
        elif name in uniforms.GROUPS:
            if wide or not uniforms.layout.kernel(source, name, native=True):
                return {"unrun": "unverified native OpenCL uniform layout or indexing"}
            result = uniforms.cl_launch(queue, source, name, native=True)
        else:
            layout = _interface(source, name, wide=wide)
            if layout is None:
                return {"unrun": "unverified native OpenCL storage layout or indexing"}
            names, _ = layout
            buffers, initial = _inputs(names, name, wide=wide)
            reads = []
            for inputs in _uploads(name, buffers):
                words = opencl_compute._dispatch(
                    queue, source, inputs, initial, grid=ids.grid(name, wide)
                )
                if words is None:
                    return {"corrupted": True}
                reads.append(words)
            result = reads[0] if len(reads) == 1 else np.concatenate(reads)
    except (cl.Error, RuntimeError, ValueError) as error:
        return {"unrun": str(error)}
    if result is None:
        return {"corrupted": True}
    if name in records.triples.NAMES:
        result = records.triples.defined(result)
    return {"words": result.tolist(), "version": queue.device.version}


def dispatch(driver, identity, job):
    """Inside the EGL worker. Launch the unchanged ES program with fresh buffers."""
    from . import execution, linking, opencl_from_gles

    if identity != gles_compute.RUNTIME:
        return {"unrun": "no llvmpipe ES context"}
    version = (driver.glGetString(linking._GL_VERSION) or b"").decode(errors="replace")
    source, names = job["opencl_pair"], job["inputs"]
    linked = driver.link(linking.SHADER_TYPES["compute"], source)
    if linked["status"] != "linked":
        return {"version": version, "wrong": execution.REJECTED, "log": linked["log"]}
    output = job["output"]
    name, wide = job["feature"], job.get("wide", False)
    if name in images.GROUPS:
        return images.es_launch(driver, job, version)
    if name in uniforms.GROUPS:
        return uniforms.es_launch(job, version)
    if name in records.GROUPS:
        layout = records.LAYOUTS[name]
        valid = records.es(source, name, native=job.get("native", False))
        if (
            wide
            or job["first_binding"] != 0
            or output != layout.output
            or tuple(names) != layout.inputs
            or valid is None
        ):
            return {"unrun": "unverified ES storage layout or indexing"}
        if not valid:
            return {"version": version, "wrong": execution.REBOUND}
        return _read_es(job, version)
    if name in exchanges.LANE_PROBES:
        if (
            job["first_binding"] != 0
            or output != "float"
            or tuple(names) != (exchanges.input_name(name, wide),)
            or not exchanges.safe(
                source,
                name,
                "gles",
                wide,
                job.get("template"),
                native=job.get("native", False),
            )
        ):
            if name in calls.GROUPS:
                if not job.get("native") and calls.rebound(
                    source, name, job.get("template")
                ):
                    return {"version": version, "wrong": execution.REBOUND}
                return {"unrun": "unverified ES helper or stage"}
            return {"unrun": "unverified ES workgroup or shared storage"}
        return _read_es(job, version)
    types = {"iin": "int", "fin": "float", "uin": "uint", "outp": output}
    check = opencl_from_gles.profile(job["feature"]) if job.get("native") else None
    if check is opencl_from_gles.opencl_es_barrier:
        if (
            wide
            or job["first_binding"] != 0
            or names != ["uin"]
            or output != "uint"
            or not check.bounded(source, native=True)
        ):
            return {"unrun": "unverified ES barrier schedule"}
        return _read_es(job, version, check, groups=1)
    declarations = re.findall(
        r"layout\(std430, binding = (\d+)\) buffer \w+ \{ (\w+) (\w+)\[\]; \};",
        source,
    )
    params = [*names, "outp"]
    first_binding = job["first_binding"]
    # Match the template by binding, type and variable, independent of declaration order.
    # An unfamiliar buffer representation is not proof of a different binding.
    resources = source
    if job["feature"] in gles_opencl_atomics.OPERATIONS:
        resources = gles_opencl_atomics.remaining(source)
    elif job["feature"] in gles_opencl_atomics.CELLS and not job.get("native"):
        resources = gles_opencl_atomics.cell_resources(source)
        if resources is None:
            return {"unrun": "unverified ES shared cell"}
    if job["feature"] in COMPUTE:
        sized = ids.es_size(source, wide)
    else:
        dimensions = gles_compute._SIZE.findall(source)
        sized = ("x", "1") in dimensions and all(size == "1" for _, size in dimensions)
    if (
        not sized
        or len(declarations) != len(gles_compute._BLOCK.findall(source))
        or gles_compute._extra_resources(
            resources, job["feature"], native=bool(job.get("native"))
        )
    ):
        return {"unrun": "unverified ES storage layout or workgroup"}
    if sorted(declarations) != [
        (str(i), types[n], n) for i, n in enumerate(params, start=first_binding)
    ]:
        return {"version": version, "wrong": execution.REBOUND}
    bounded = _per_invocation
    if check and name == "smoothstep":
        bounded = check.smoothstep_bounded
    elif check:
        bounded = check.bounded
    elif job["feature"] in gles_opencl_atomics.OPERATIONS:
        bounded = gles_opencl_atomics.bounded
    elif name in gles_opencl_functions.TERNARY:
        bounded = gles_opencl_functions.ternary_bounded
    elif name == "cross":
        bounded = gles_opencl_functions.cross_bounded
    elif job["feature"] in gles_opencl_functions.FUNCTIONS:
        bounded = gles_opencl_functions.bounded
    version_line = "#version 320 es\n" if job.get("native") else "#version 310 es\n"
    if name == "fma" and not job.get("native"):
        # A precise fma can require ES 3.20. An integer implementation
        # can use 3.10. The device must link the original version.
        version_line = ("#version 310 es\n", "#version 320 es\n")
    address = "uint i = gl_GlobalInvocationID.x;"
    if wide:
        address = ids.ES_INDEX if job.get("native") else ids.ES_TRANSLATED_INDEX
    before, index, body = source.partition(address)
    body = scalar_operators.block_stores(body, job["feature"])
    if (
        not index
        or not before.startswith(version_line)
        or "#" in before[1:]
        or not bounded(body)
        or re.search(r"\b(?:fin|iin|uin|outp)\b(?!\[\];)", before)
    ):
        return {"unrun": "unverified ES storage indexing"}
    return _read_es(job, version, check)


def _read_es(job, version, check=None, *, groups=None):
    from . import execution

    source, names = job["opencl_pair"], job["inputs"]
    name, wide = job["feature"], job.get("wide", False)
    if wide:
        groups = 32 if name in exchanges.GROUPS else ids.ES_GROUPS
    try:
        import moderngl
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    buffers, initial = (
        check.samples(name)[:2]
        if check
        else _inputs(names, name, wide=wide, from_es=job.get("native", False))
    )
    combined = []
    uploads = (buffers,) if check else _uploads(name, buffers)
    for inputs in uploads:
        try:
            reads, _ = gles_compute._readbacks(
                moderngl.get_context(),
                source,
                [data.tobytes() for data in inputs],
                initial.tobytes(),
                [None],
                first_binding=job["first_binding"],
                groups=groups,
            )
        except (RuntimeError, moderngl.Error) as error:
            return {"unrun": str(error)}
        ((data, changed),) = reads
        words = np.frombuffer(data, np.uint32)
        if words.size != initial.size:
            return {"unrun": "incomplete ES readback"}
        count = len(initial) - opencl_compute._GUARD_WORDS
        if changed or not np.array_equal(words[count:], initial[count:]):
            return {"version": version, "wrong": execution._BROKEN["memory-corruption"]}
        words = words[:count]
        if check:
            words = check.components(name, words)
        elif name in records.triples.NAMES and not job.get("native"):
            words = records.triples.defined(words)
        if check or name != "smoothstep":
            return {"version": version, "words": words.tolist()}
        combined.extend(words.tolist())
    return {"version": version, "words": combined}


def _complete(record, name, *, count=None):
    words = record.get("words")
    if count is None and name == "smoothstep":
        count = gles_opencl_functions.SMOOTHSTEP_UPLOADS * _count(name)
    return (
        isinstance(words, list)
        and len(words) == (_count(name) if count is None else count)
        and all(type(word) is int and 0 <= word <= 0xFFFFFFFF for word in words)
    )


def judge(row, native, other, devices):
    from . import execution

    runtime = "-to-".join(devices)
    if other.get("failure") in execution.RUNTIME_FAILURES:
        failure = other["failure"]
        log = other.get("unrun") or failure
        return replace(
            row, unrun=f"on {runtime}, {log}", runtime_failures={runtime: failure}
        )
    reason = other.get("wrong")
    if (
        other.get("unrun")
        or not other.get("version")
        or not (
            reason or _complete(other, row.feature.name, count=len(native["words"]))
        )
    ):
        language = "ES" if devices[1] == gles_compute.RUNTIME else "OpenCL"
        message = other.get("unrun") or f"no translated {language} readback"
        return replace(row, unrun=f"on {devices[1]}, {message}")
    detail = other.get("log", "")[:600]
    if not reason:
        for index, (expected, actual) in enumerate(
            zip(native["words"], other["words"])
        ):
            if actual != expected:
                reason = execution.DIVERGED
                detail = f"Word {index}: expected 0x{expected:08x}, got 0x{actual:08x}."
                break
    if not reason:
        return replace(row, runtime=runtime)
    return replace(
        row,
        runtime=runtime,
        outcome="wrong",
        detail=f"on {runtime}, the translation {reason}\n{detail}\n{native['version']}. {other['version']}.",
    )


def run(items, root):
    yield from ids.run(items, root, _launch)


def _native_difference(feature, record):
    if feature == CONTROL:
        _, expected = _control_samples()
    elif (
        feature.name in narrow.NAMES or feature.name in gles_opencl_functions.FUNCTIONS
    ):
        profile = narrow if feature.name in narrow.NAMES else gles_opencl_functions
        _, expected = profile.samples(feature.name)
    else:
        expected = None
    if expected is not None:
        for index, (want, got) in enumerate(zip(expected, record["words"])):
            if want != got:
                return f"Word {index}: expected 0x{want:08x}, got 0x{got:08x}. {record['version']}."
    kind = "storage" if feature.category == "resource" else "scalar"
    return f"PoCL returned different words for the {kind} probe."


def _launch(items, root, *, wide=False):
    from . import linking

    for start in range(0, len(items), 48):
        batch = items[start : start + 48]
        path = root / str(start)
        mode = {"wide": True} if wide else {}
        jobs = [
            (
                i,
                r.feature.name,
                "",
                {
                    "reference": r.sources[0],
                    **mode,
                    **exchanges.proof(r, wide, native=True),
                },
            )
            for i, r in batch
        ]
        native = opencl_compute._batch((path / "opencl", jobs))
        shaders = []
        for i, row in batch:
            record = native.get(i, {})
            if record.get("corrupted"):
                yield i, replace(
                    row,
                    unrun=f"on {RUNTIME}, its native probe changed an input or the output guard",
                )
            elif (
                record.get("unrun")
                or not record.get("version")
                or not _complete(record, row.feature.name)
            ):
                reason = record.get("unrun") or "no native OpenCL readback"
                yield i, replace(row, unrun=f"on {opencl_compute.RUNTIME}, {reason}")
            elif not _expected(row.feature, record["words"], wide=wide):
                detail = _native_difference(row.feature, record)
                yield i, replace(
                    row,
                    unrun=f"on {RUNTIME}, its native probe diverged from the expected output\n{detail}",
                )
            else:
                names, output = _interface(row.sources[0], row.feature.name, wide=wide)
                shaders.append(
                    {
                        "id": i,
                        "opencl_pair": row.sources[1],
                        **mode,
                        **exchanges.proof(row, wide),
                        # Program constants reserve bindings before the kernel arguments.
                        # The native source determines the offset, never the ES declarations.
                        "first_binding": row.storage_offset,
                        "inputs": names,
                        "output": output,
                        "feature": row.feature.name,
                    }
                )
        if shaders:
            replies, device = linking._link_chunk(
                linking.CONTEXTS["gles"][0], shaders, path / "gles"
            )
            rows = dict(batch)
            for job in shaders:
                i = job["id"]
                other = replies.get(i, {}) if device == gles_compute.RUNTIME else {}
                yield i, judge(rows[i], native[i], other, DEVICES)
