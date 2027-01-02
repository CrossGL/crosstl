"""Native compute adapters for the harness's ordered storage-buffer ABI.

Each adapter binds the input files at slots 0 through n-1 and ``output.bin`` at slot n of the job directory,
dispatches ``ceil(threads / group)`` workgroups along X, and writes every buffer back so the runner can
check the output and confirm that every input buffer and the output guard words were not overwritten. When the job
has a constants block, ``constants.bin`` is bound read-only as that API's uniform or constant buffer at the slot
discovered in the artifact, or pushed as push constants. Every adapter reports the identity of the device that ran
the job; the runner rejects a result from an unexpected driver.
"""

import os
import re
import struct
from pathlib import Path

from . import directx_resources, metal_textures
from .process import run

CONSTANTS = "constants.bin"
VULKAN_TIMEOUT = 15

# The Metal Shading Language version of every Metal compile: ``xcrun metal -std=metal3.1`` offline and
# ``MTLCompileOptions.languageVersion`` in the driver. Left unset, the driver picks its own default, which is the
# newest version on an Apple GPU but older than 3.1 on the Apple Paravirtual device of hosted macOS runners, so one
# artifact compiled under two languages. MSL 3.1 is the first with ``bfloat`` (MSL specification section 2.1).
METAL_LANGUAGE_VERSION = (3, 1)
# An artifact that MSL 3.1 rejects compiles under the oldest later version that accepts it, offline and then in the
# driver: ``coherent(device)`` arrives in MSL 3.2, ``pack_float_to_snorm10a2`` in 4.0 and the atomic functions without
# ``_explicit`` in 4.1, the version the coverage validators check (tools/coverage/validators.py METAL_STANDARD). An
# artifact keeps one language either way, and every artifact MSL 3.1 accepts keeps 3.1.
METAL_LANGUAGE_VERSIONS = ((3, 1), (3, 2), (4, 0), (4, 1))


class RuntimeUnavailable(RuntimeError):
    """The runtime or a capability required for the probe is absent."""


class DriverRejected(RuntimeError):
    """The driver's own compiler or pipeline creation refused an artifact the offline checker accepted."""


class ExecutionTimeout(RuntimeError):
    """The dispatch did not complete in time, for example because a translated loop no longer terminates."""


def buffer_files(input_count):
    """Storage files in binding order, retaining the existing single-input filenames."""
    if input_count < 1:
        raise ValueError("At least one input buffer is required")
    return (
        "input.bin",
        *(f"input{slot}.bin" for slot in range(1, input_count)),
        "output.bin",
    )


def _groups(job):
    return (job["threads"] + job["group"][0] - 1) // job["group"][0]


def _expect(job, identity):
    if job.get("expect") and job["expect"] not in identity:
        raise RuntimeError(f"Expected a {job['expect']} device, ran on {identity}")
    return identity


def _constants(job, *kinds):
    """The job's constants block and its bytes, or ``(None, None)``; a block kind the API lacks is a harness error."""
    block = job.get("constants")
    if block is None:
        return None, None
    if block["kind"] not in kinds:
        raise RuntimeError(
            f"{job['runtime']} cannot bind a {block['kind']} constants block"
        )
    return block, (Path(job["directory"]) / CONSTANTS).read_bytes()


def metal_language_version(metal, version=METAL_LANGUAGE_VERSION):
    """``version`` as an ``MTLLanguageVersion``, whose value is the major version shifted left 16."""
    major, minor = version
    return getattr(metal, f"MTLLanguageVersion{major}_{minor}", major << 16 | minor)


def _metal_function(Metal, library, entry):
    """The entry function, specialized when it declares ``[[function_constant(n)]]`` values.

    A function that reads function constants builds a pipeline only once specialized (Metal Shading Language
    Specification, "Program Scope Function Constants"). The harness sets no value, so ``is_function_constant_defined``
    is false for each constant and the kernel takes the default it writes, as a SPIR-V, GLSL or HLSL kernel does
    without a specialization value.
    """
    function = library.newFunctionWithName_(entry)
    if function is None:
        raise RuntimeError(f"Missing Metal entry {entry}")
    constants = function.functionConstantsDictionary()
    if constants is None or not len(constants):
        return function
    function, error = library.newFunctionWithName_constantValues_error_(
        entry, Metal.MTLFunctionConstantValues.new(), None
    )
    if function is None:
        raise DriverRejected(f"Metal function specialization: {error}")
    return function


def execute_metal(job):
    import Metal

    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        raise RuntimeError("No Metal device")
    identity = _expect(job, str(device.name()))
    options = Metal.MTLCompileOptions.new()
    options.setLanguageVersion_(
        metal_language_version(
            Metal, tuple(job.get("metal_language", METAL_LANGUAGE_VERSION))
        )
    )
    strict = job["config"] == "strict"
    options.setMathMode_(Metal.MTLMathModeSafe if strict else Metal.MTLMathModeFast)
    options.setMathFloatingPointFunctions_(
        Metal.MTLMathFloatingPointFunctionsPrecise
        if strict
        else Metal.MTLMathFloatingPointFunctionsFast
    )
    library, error = device.newLibraryWithSource_options_error_(
        Path(job["artifact"]).read_text(), options, None
    )
    if library is None:
        raise DriverRejected(f"Metal driver compile: {error}")
    function = _metal_function(Metal, library, job["entry"])
    pipeline, error = device.newComputePipelineStateWithFunction_error_(function, None)
    if pipeline is None:
        raise DriverRejected(f"Metal pipeline: {error}")
    if pipeline.maxTotalThreadsPerThreadgroup() < job["group"][0]:
        raise RuntimeError(
            f"Metal pipeline allows {pipeline.maxTotalThreadsPerThreadgroup()} threads per group"
        )
    buffers = []
    for binding, filename in zip(
        job["bindings"], buffer_files(len(job["bindings"]) - 1)
    ):
        data = (Path(job["directory"]) / filename).read_bytes()
        buffer = device.newBufferWithBytes_length_options_(
            data, len(data), Metal.MTLResourceStorageModeShared
        )
        if buffer is None:
            raise RuntimeError("Metal buffer allocation failed")
        buffers.append((binding, buffer, filename))
    sizes = []
    for record in job.get("sizes", ()):
        # The number of units the bound buffer holds, as the artifact's size buffer declares them.
        measured = next(b for slot, b, _ in buffers if slot == record["of"])
        data = struct.pack("<I", measured.length() // record["unit"])
        buffer = device.newBufferWithBytes_length_options_(
            data, len(data), Metal.MTLResourceStorageModeShared
        )
        if buffer is None:
            raise RuntimeError("Metal size buffer allocation failed")
        sizes.append((record["slot"], buffer))
    block, data = _constants(job, "uniform")
    constants = None
    if block is not None:
        constants = device.newBufferWithBytes_length_options_(
            data, len(data), Metal.MTLResourceStorageModeShared
        )
        if constants is None:
            raise RuntimeError("Metal constants allocation failed")
    command = device.newCommandQueue().commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    for binding, buffer, _ in buffers:
        encoder.setBuffer_offset_atIndex_(buffer, 0, binding)
    for slot, buffer in sizes:
        encoder.setBuffer_offset_atIndex_(buffer, 0, slot)
    if constants is not None:
        encoder.setBuffer_offset_atIndex_(constants, 0, block["slot"])
    # Held until the command buffer completes.
    textures = metal_textures.bind(Metal, device, encoder, job)
    # Metal hosts dispatch exactly `threads` threads (non-uniform threadgroups); the other APIs can only launch
    # whole workgroups, which is the hazard the partial-threadgroup cases measure.
    encoder.dispatchThreads_threadsPerThreadgroup_(
        Metal.MTLSizeMake(job["threads"], 1, 1), Metal.MTLSizeMake(*job["group"])
    )
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    del textures
    if command.error() is not None:
        raise RuntimeError(f"Metal execution: {command.error()}")
    for _, buffer, filename in buffers:
        (Path(job["directory"]) / filename).write_bytes(
            bytes(buffer.contents().as_buffer(buffer.length()))
        )
    return {"device": identity, "runtime": job["runtime"]}


def execute_opengl(job):
    import moderngl

    from . import glsl_resources

    if job.get("ordered"):
        # llvmpipe reads its thread count when the worker's first context starts; without threads it runs the
        # workgroups in index order, so atomic results do not depend on scheduling (:mod:`.glsl_resources`).
        os.environ["LP_NUM_THREADS"] = "0"
    context = moderngl.create_standalone_context(require=430, backend="egl")
    buffers, shader, resources = [], None, {}
    try:
        identity = _expect(
            job, f"{context.info['GL_RENDERER']}; {context.info['GL_VERSION']}"
        )
        # The driver compile is the "real driver" check for GLSL output.
        try:
            shader = context.compute_shader(Path(job["artifact"]).read_text())
        except moderngl.Error as error:
            raise DriverRejected(str(error)) from error
        for binding, filename in zip(
            job["bindings"], buffer_files(len(job["bindings"]) - 1)
        ):
            buffer = context.buffer((Path(job["directory"]) / filename).read_bytes())
            buffers.append((buffer, filename))
            buffer.bind_to_storage_buffer(binding)
        block, data = _constants(job, "uniform")
        if block is not None:
            constants = context.buffer(data)
            buffers.append((constants, None))
            constants.bind_to_uniform_block(block["slot"])
        resources = glsl_resources.bind(job)
        shader.run(group_x=_groups(job))
        if job.get("read_storage"):
            context.memory_barrier(
                moderngl.TEXTURE_UPDATE_BARRIER_BIT | moderngl.BUFFER_UPDATE_BARRIER_BIT
            )
        context.finish()
        if job.get("read_storage"):
            data = glsl_resources.read_storage(job, resources)
            (Path(job["directory"]) / "storage.bin").write_bytes(data)
        for buffer, filename in buffers:
            if filename is not None:
                (Path(job["directory"]) / filename).write_bytes(buffer.read())
        return {"device": identity, "runtime": job["runtime"]}
    finally:
        glsl_resources.release(resources)
        for buffer, _ in buffers:
            buffer.release()
        if shader is not None:
            shader.release()
        context.release()


def _vulkan_grid(job):
    """Keep multidimensional local sizes separate from dispatch dimensions."""
    x, y, z = job["group"]
    if "dispatch_groups" not in job:
        if (y, z) != (1, 1):
            raise ValueError("Missing explicit dispatch for a 2D local size")
        return _groups(job), 1, 1
    groups = tuple(job["dispatch_groups"])
    if (
        len(groups) != 3
        or groups[1:] != (1, 1)
        or any(type(n) is not int or n < 1 for n in (*groups, x, y, z))
        or y == 1
        or z != 1
        or x * y > 128
        or type(job["threads"]) is not int
        or groups[0] * x * y != job["threads"]
        or "specialization" in job
    ):
        raise ValueError("Invalid dispatch for a fixed 2D local size")
    return groups


def execute_vulkan(job):
    executable = os.environ.get("CROSSTL_CONFORMANCE_VKRUN", "vkrun")
    directory = Path(job["directory"])
    args = [executable, job["binary"], job["entry"], *_vulkan_grid(job)]
    if "specialization" in job:
        args.append(f"spec0:{job['specialization']:08x}")
    for binding, filename in zip(
        job["bindings"], buffer_files(len(job["bindings"]) - 1)
    ):
        args.append(f"{binding}:inout:{directory / filename}")
    if job.get("constants") == {"kind": "uniform-addresses", "slot": 0}:
        # vkrun fills the uniform from its live buffers, in argument order.
        if (
            tuple(job["bindings"]) != ("1.2", 1, 2)
            or tuple(job["group"]) != (1, 1, 1)
            or job["threads"] != 1
            or job.get("resources")
        ):
            raise ValueError("Unexpected device-address bindings or thread count")
        args.append("0:uniform-addresses:-")
        block = None
    else:
        block, _ = _constants(job, "uniform", "push")
    if block is not None and block["kind"] == "push":
        args.append(f"push:{directory / CONSTANTS}")
    elif block is not None:
        # vkrun reads ``B`` as set 0 binding B and ``S.B`` as set S binding B.
        slot = (
            f"{block['set']}.{block['slot']}"
            if block.get("set")
            else f"{block['slot']}"
        )
        args.append(f"{slot}:uniform:{directory / CONSTANTS}")
    if job.get("resources"):
        from . import vulkan_resources

        # The images, samplers and texel buffers :mod:`.vulkan_resources` describes.
        args.append(f"res:{vulkan_resources.manifest(job['resources'], directory)}")
    if job.get("read_storage"):
        args.append(f"readback:{directory / 'storage.bin'}")
    # lavapipe runs the workgroups in index order without worker threads, so image atomics do not depend on
    # scheduling (:mod:`.vulkan_resources`).
    env = {**os.environ, "LP_NUM_THREADS": "0"} if job.get("ordered") else None
    return _run_vulkan(job, args, env)


def execute_vulkan_callable(job):
    """Launch exactly one ray and collect the caller result and callee trace separately."""
    return _ray_stages(job, "callable")


def execute_vulkan_miss(job):
    """Trace two rays and read the fixed caller's payload and launch log."""
    return _ray_stages(job, "miss")


def execute_vulkan_payload(job):
    """Run one caller and collect the incoming ray and payload from a fixed miss stage."""
    return _ray_stages(job, "payload")


def execute_vulkan_hit(job):
    """Launch a hit and a masked miss with a selected hit-group entry."""
    stage = job.get("stage")
    if stage not in ("report", "attributes", "any", "closest"):
        raise ValueError("Expected a procedural or triangle hit stage")
    return _ray_stages(job, stage)


def _ray_stages(job, stage):
    procedural = stage in ("report", "attributes")
    triangle = stage in ("any", "closest")
    if (triangle and "intersection" in job) or (not triangle and "any_hit" in job):
        raise ValueError("Unexpected hit shader for the selected scene")
    seed = job["seed"]
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Expected a binary32 seed word")
    if type(job.get("vulkan_memory_model", False)) is not bool:
        raise ValueError("Expected a Boolean Vulkan memory model selection")
    options = {
        "callee_entry": stage == "callable",
        "scene_first": stage == "payload",
        "ray_query": stage == "payload" or procedural,
        "reflected": procedural,
        "indexed": procedural,
        "grid": procedural,
    }
    for option, allowed in options.items():
        if option in job and (not allowed or type(job[option]) is not bool):
            raise ValueError(f"Invalid {option} option for a {stage} launch")
    if job.get("indexed") and (stage != "attributes" or job.get("reflected")):
        raise ValueError("Indexed hits require an unreflected closest-hit launch")
    if job.get("grid") and (
        stage != "attributes" or job.get("indexed") or job.get("reflected")
    ):
        raise ValueError("Grid launches require an ordinary closest-hit scene")
    secondary = "callable" if stage == "callable" else "miss"
    modules = ("binary", secondary)
    if procedural or triangle:
        modules += ("any_hit" if triangle else "intersection", "closest")
    if not all(
        isinstance(job.get(key), str) and job[key] for key in (*modules, "entry")
    ):
        raise ValueError("Expected ray pipeline modules and an entry")

    directory = Path(job["directory"])
    output_words = 12 if stage == "miss" or procedural or triangle else 8
    output, trace = directory / "caller.bin", directory / f"{stage}.bin"
    for path in (output, trace):
        path.unlink(missing_ok=True)
    args = [
        os.environ.get("CROSSTL_CONFORMANCE_VKRUN", "vkrun"),
        "--callable" if stage == "callable" else f"--ray-{stage}",
        job["binary"],
        job[secondary],
        job["entry"],
        output,
        trace,
        f"{seed:08x}",
    ]
    if procedural or triangle:
        args.extend(job[key] for key in modules[2:])
    if job.get("vulkan_memory_model"):
        args.append("--vulkan-memory-model")
    if job.get("callee_entry"):
        args.append("--callee")
    if job.get("scene_first"):
        args.append("--scene-first")
    if job.get("ray_query"):
        args.append("--ray-query")
    if job.get("reflected"):
        args.append("--reflect-instance")
    if job.get("indexed"):
        args.append("--indexed-hit")
    if job.get("grid"):
        args.append("--dispatch-grid")
    identity = _run_vulkan(job, args)
    for path, words in ((output, output_words), (trace, 34)):
        if not path.is_file() or path.stat().st_size != words * 4:
            raise RuntimeError(f"Expected {words} Vulkan words in {path.name}")
    return identity


def execute_vulkan_draw(job):
    """Draw a graphics fixture with a fresh readback."""
    executable = os.environ.get("CROSSTL_CONFORMANCE_VKRUN", "vkrun")
    colors = job["colors"]
    depth = job.get("depth", False)
    point = job.get("point", False)
    reader = job.get("sample_reader")
    standard = job.get("standard_samples", False)
    if type(standard) is not bool or (standard and reader is None):
        raise ValueError("Standard sample locations require a multisample draw")
    if type(colors) is not int or colors not in (1, 2):
        raise ValueError("Expected one or two color attachments")
    if type(depth) is not bool or (depth and colors != 1):
        raise ValueError("Depth readback requires exactly one color attachment")
    if type(point) is not bool or (point and (depth or colors != 1)):
        raise ValueError(
            "A point draw requires a single color attachment without depth"
        )
    route = job.get("route", "")
    capture = job.get("capture")
    captures = {
        "vertex": "--capture-vertices",
        "instance": "--capture-instances",
        "base-vertex": "--capture-base-vertex",
        "base-instance": "--capture-base-instance",
        "draw-index": "--capture-draw-index",
        "point-size": "--capture-point-size",
        "clip-distance": "--capture-clip-distance",
        "cull-distance": "--capture-cull-distance",
    }
    parameters = job.get("draw_parameters", False)
    if type(parameters) is not bool or (parameters and capture is None):
        raise ValueError("Draw parameters require a vertex capture")
    if capture is not None and (
        not isinstance(capture, str)
        or not capture
        or not isinstance(route, str)
        or route not in captures
        or (not parameters and route in ("base-vertex", "base-instance", "draw-index"))
        or (parameters and route in ("point-size", "clip-distance", "cull-distance"))
        or job.get("geometry_shader")
    ):
        raise ValueError(
            "Vertex capture requires a geometry reader and a vertex or instance rate"
        )
    fragment_routes = {
        "helper-invocation": ("--draw-helper", 1),
        "texture": ("--draw-texture", 1),
        "shadow": ("--draw-shadow", 1),
        "projected-shadow": ("--draw-projected-shadow", 1),
        "layer": ("--draw-layers", 2),
        "viewport-index": ("--draw-viewports", 1),
        "view-index": ("--draw-views", 3),
        "stencil-export": ("--draw-stencil", 1),
    }
    sampling = route in ("texture", "shadow", "projected-shadow")
    geometry = job.get("geometry")
    routes = captures if capture is not None else ("", *fragment_routes)
    if geometry is not None:
        from .vulkan_geometry import TOPOLOGIES

        if (
            not isinstance(geometry, str)
            or not geometry
            or not isinstance(route, str)
            or capture is not None
            or job.get("geometry_shader")
        ):
            raise ValueError(
                "A geometry draw requires one geometry probe and its input topology"
            )
        routes = (
            *TOPOLOGIES,
            "feedback",
            "stream-zero",
            "stream-zero-feedback",
            "streams",
            "streams-feedback",
        )
    evaluation = job.get("evaluation")
    mesh = job.get("mesh")
    task = job.get("task")
    if route in (
        "mesh-task-payload",
        "task",
        "task-workgroup-id",
        "task-payload-array",
        "task-local-invocation-index",
    ):
        if (
            not isinstance(task, str)
            or not task
            or mesh is None
            or job.get("geometry_shader")
        ):
            raise ValueError("A payload draw needs a task fixture and a mesh shader")
    elif task is not None:
        raise ValueError("Only a mesh payload draw accepts a task fixture")
    mesh_routes = {
        "mesh": ("--draw-mesh-triangle", 1),
        "mesh-task-payload": ("--draw-mesh-payload", 1),
        "task": ("--draw-task", 1),
        "task-payload-array": ("--draw-task-array", 1),
        "task-local-invocation-index": ("--draw-task-lanes", 1),
        "task-workgroup-id": ("--draw-task-groups", 1),
        "mesh-layer": ("--draw-mesh-layers", 2),
        "mesh-viewport-index": ("--draw-mesh-viewports", 1),
        "mesh-workgroup-id": ("--draw-mesh-groups", 1),
        "mesh-points-lines": ("--draw-mesh-points-lines", 1),
    }
    if mesh is not None:
        if (
            not isinstance(mesh, str)
            or not mesh
            or not isinstance(route, str)
            or job.get("vertex") is not None
            or evaluation is not None
            or geometry is not None
            or capture is not None
        ):
            raise ValueError("A mesh draw replaces the other pre-raster stages")
        routes = mesh_routes
    if evaluation is not None:
        if (
            not isinstance(evaluation, list)
            or len(evaluation) != 3
            or not all(isinstance(path, str) and path for path in evaluation)
            or geometry is not None
            or capture is not None
            or job.get("geometry_shader")
        ):
            raise ValueError(
                "A patch draw needs a control shader, an evaluation shader and a geometry reader"
            )
        routes = ("triangles", "quads", "isolines", "control", "control-32")
    if route not in routes or (
        route and (colors != 1 or point or depth or reader is not None)
    ):
        raise ValueError(
            "A vertex, geometry, multiview, stencil, helper, layer or viewport draw requires one single-sample color attachment"
        )
    layers = 1
    mode = "--draw" if colors == 1 else "--draw-mrt"
    if capture is not None:
        mode = captures[route]
    elif geometry is not None:
        mode = "--geometry-" + route
    elif mesh is not None:
        mode, layers = mesh_routes[route]
    elif evaluation is not None:
        mode = {"control": "--control-triangles", "control-32": "--control-32"}.get(
            route, "--evaluate-" + route
        )
    elif route:
        if sampling and (
            job.get("geometry_shader") or job.get("vulkan_memory_model") is not True
        ):
            raise ValueError(
                "A sampling draw requires the Vulkan memory model without geometry"
            )
        mode, layers = fragment_routes[route]
    elif reader is not None:
        if not isinstance(reader, str) or not reader or point or depth or colors != 1:
            raise ValueError(
                "A multisample draw requires a reader and a single color attachment"
            )
        mode = "--draw-standard-samples" if standard else "--draw-samples"
    elif point:
        mode = "--draw-point"
    elif depth:
        mode = "--draw-depth"
    output = Path(job["directory"]) / "pixels.bin"
    output.unlink(missing_ok=True)
    args = [
        executable,
        mode,
        mesh if mesh is not None else job["vertex"],
        job["binary"],
        job["entry"],
        output,
    ]
    if sampling:
        directory = output.parent
        args.extend(
            f"{i}:inout:{directory / name}" for i, name in enumerate(buffer_files(1))
        )
        args.append(f"res:{directory / 'resources.txt'}")
    if reader is not None:
        args.append(reader)
    if capture is not None:
        args.append(capture)
    if geometry is not None:
        args.append(geometry)
    if evaluation is not None:
        args.extend(evaluation)
    if task is not None:
        args.append(task)
    if job.get("vulkan_memory_model"):
        args.append("--vulkan-memory-model")
    if job.get("geometry_shader"):
        args.append("--geometry-shader")
    if parameters:
        args.append("--draw-parameters")
    identity = _run_vulkan(job, args)
    # The optional depth or S8_UINT plane follows the tightly packed RGBA32F image.
    outputs = 4 if reader is not None else colors * layers
    expected = (outputs * 4 + int(depth)) * 4 * 4 * 4
    if route == "stencil-export":
        expected += 4 * 4
    if not output.is_file() or output.stat().st_size != expected:
        raise RuntimeError("Missing or incomplete Vulkan color readback")
    return identity


def _run_vulkan(job, args, env=None):
    result = run(args, timeout=job.get("timeout", VULKAN_TIMEOUT), env=env)
    if result.status == "timeout":
        raise ExecutionTimeout(f"vkrun exceeded {job.get('timeout', VULKAN_TIMEOUT)} s")
    if result.status == "unavailable" or (
        result.returncode == 3 and result.log.startswith("unavailable ")
    ):
        raise RuntimeUnavailable(
            result.log.removeprefix("unavailable ").strip()[-1500:]
        )
    if re.match(
        r"error (vkCreateShaderModule|vkCreateComputePipelines|vkCreateGraphicsPipelines|vkCreateRayTracingPipelinesKHR)",
        result.log,
    ):
        raise DriverRejected(result.log[-1500:])
    if result.status != "accepted" or not result.log.startswith("ok"):
        raise RuntimeError(f"Vulkan execution {result.status}: {result.log[-1500:]}")
    fields = dict(re.findall(r"^(\w+)=(.*)$", result.log, flags=re.M))
    if "device" not in fields or "driver" not in fields:
        raise RuntimeError("The Vulkan runner did not report its driver and device")
    identity = _expect(
        job, f"{fields['driver']} {fields.get('driver_info', '')} on {fields['device']}"
    )
    return {"runtime": job["runtime"], "device": identity, "api": fields.get("api")}


def file_version(path):
    """Fixed file version of a Windows DLL on disk, or ``None``."""
    import ctypes
    from ctypes import wintypes

    version = ctypes.WinDLL("version", use_last_error=True)
    version.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, wintypes.LPDWORD]
    version.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    version.GetFileVersionInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
    ]
    version.GetFileVersionInfoW.restype = wintypes.BOOL
    version.VerQueryValueW.argtypes = [
        wintypes.LPCVOID,
        wintypes.LPCWSTR,
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.UINT),
    ]
    version.VerQueryValueW.restype = wintypes.BOOL
    size = version.GetFileVersionInfoSizeW(path, None)
    data = ctypes.create_string_buffer(size) if size else None
    fixed = wintypes.LPVOID()
    length = wintypes.UINT()
    if (
        data is None
        or not version.GetFileVersionInfoW(path, 0, size, data)
        or not version.VerQueryValueW(
            data, "\\", ctypes.byref(fixed), ctypes.byref(length)
        )
        or length.value < 16
    ):
        return None
    # VS_FIXEDFILEINFO starts with dwSignature, dwStrucVersion, dwFileVersionMS, dwFileVersionLS.
    words = ctypes.cast(fixed, ctypes.POINTER(wintypes.DWORD * 4)).contents
    if words[0] != 0xFEEF04BD:
        return None
    high, low = words[2], words[3]
    return f"{high >> 16}.{high & 0xFFFF}.{low >> 16}.{low & 0xFFFF}"


def _warp_identity(job, name, path):
    """The adapter name plus the d3d10warp.dll the worker loaded; CROSSTL_CONFORMANCE_WARP_VERSION pins it."""
    version = file_version(path) if path else None
    wanted = os.environ.get("CROSSTL_CONFORMANCE_WARP_VERSION")
    if wanted and version != wanted:
        raise RuntimeError(
            f"Expected d3d10warp.dll {wanted}, loaded {version or 'no version'} from {path or 'nowhere'}"
        )
    return _expect(job, f"{name}; d3d10warp {version or 'unknown'}")


def _d3d12_software_device():
    import compushady
    from compushady import config

    config.set_backend("d3d12")
    devices = [
        device
        for device in compushady.get_discovered_devices()
        if not device.is_hardware
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one D3D12 software device, found {len(devices)}")
    return compushady, devices[0]


PROBE_HLSL = """RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { o[id.x] = 7u; }
"""


def d3d12_pipeline_models(dxc, directory, models):
    """Map each ``cs_6_x`` profile to ``"ok"`` or the reason DXC or pipeline creation rejected a trivial kernel.

    A device whose runtime or driver lacks a shader model refuses the pipeline with E_INVALIDARG, which is
    indistinguishable from a binding error unless the same one-UAV kernel is tried at each model in turn.
    """
    compushady, device = _d3d12_software_device()
    source = Path(directory) / "probe.hlsl"
    source.write_text(PROBE_HLSL)
    results = {}
    for model in models:
        binary = Path(directory) / f"probe_{model}.dxil"
        compiled = run([*dxc, source, "-T", model, "-E", "main", "-Fo", binary])
        if compiled.status != "accepted" or not binary.is_file():
            results[model] = f"dxc {compiled.status}: {compiled.log.strip()[-200:]}"
            continue
        buffer = compushady.Buffer(16, stride=4, device=device)
        try:
            compushady.Compute(binary.read_bytes(), uav=[buffer], device=device)
        except Exception as error:  # noqa: BLE001 - the driver's message is the result
            results[model] = f"{type(error).__name__}: {str(error).strip()}"
        else:
            results[model] = "ok"
    return device.name, results


# The request, readback and runtime-identity formats of crosstl/project/directx_runtime_worker.cpp.
D3D12_REQUEST, D3D12_READBACKS, D3D12_IDENTITY = 0x31565844, 0x31525844, 0x314C5844
D3D12_CBV, D3D12_SRV, D3D12_UAV, D3D12_RAW = 0, 1, 2, 4
D3D12_CBV_SPACE = 32
D3D12_LIBRARIES = ("d3d12.dll", "D3D12Core.dll", "d3d10warp.dll")
# Below the 60 s limit of the job process, so a dispatch that never finishes is reported as a timeout.
D3D12_TIMEOUT = 45


def d3d12_request(job, shader):
    """Encode one dispatch for the buffer-view worker: an allocation per buffer, each view at its own register.

    The inputs are ``input.bin`` and ``input<k>.bin`` at their registers in slot order, and ``output.bin`` is last.

    A ``ByteAddressBuffer`` gets a raw view (``R32_TYPELESS`` with the raw flag) and a ``StructuredBuffer`` a
    structured view of its reflected stride, as HLSL requires; the constants block becomes a constant-buffer view
    padded to 256 bytes. The job's other resources (``extras``) follow as :mod:`.directx_resources` encodes them.
    Returns the request bytes, the buffer files in allocation order and the size of every allocation.
    """
    directory = Path(job["directory"])
    allocations, views, files = [], [], []
    filenames = buffer_files(len(job["resources"]) - 1)
    for resource, filename in zip(job["resources"], filenames, strict=True):
        data = (directory / filename).read_bytes()
        register = resource["register"]
        kind = {"t": D3D12_SRV, "u": D3D12_UAV}[register[0]]
        raw = resource["kind"] == "raw"
        stride = 0 if raw else resource["stride"]
        length = len(data) if raw else len(data) - len(data) % stride
        views.append(
            (
                kind | (D3D12_RAW if raw else 0),
                int(register[1:]),
                len(allocations),
                stride,
                0,
                length,
            )
        )
        allocations.append(data)
        files.append(filename)
    encoded = [struct.pack("<4I2Q", *view) for view in views]
    block, data = _constants(job, "uniform")
    if block is not None:
        padded = data.ljust(max(256, -(-len(data) // 256) * 256), b"\0")
        space = block.get("space", 0)
        if type(space) is not int or not 0 <= space < 0xFFFFFFF0:
            raise RuntimeError("Invalid D3D12 constant-buffer register space")
        kind = D3D12_CBV_SPACE if space else D3D12_CBV
        encoded.append(
            struct.pack(
                "<4I2Q", kind, block["slot"], len(allocations), 0, 0, len(padded)
            )
        )
        if space:
            encoded[-1] += struct.pack("<I", space)
        allocations.append(padded)
    # Textures, samplers and the other resources go last, in the worker's extended views.
    extras, queue = job.get("extras", []), None
    if "d3d12_queue" in job:
        # The queue and its attached counter are read back in allocation
        # order, after the ordinary input and output, with no counter register.
        names = buffer_files(3)[1:3]
        queue = tuple((directory / filename).read_bytes() for filename in names)
        if (
            extras
            or block
            or len(files) != 2
            or job["threads"] != 1
            or tuple(job["group"]) != (1, 1, 1)
            or len(queue[0]) != 12
            or len(queue[1]) != 8
            or struct.unpack_from("<I", queue[1])[0] not in (1, 2)
        ):
            raise RuntimeError(
                "Expected a three-element queue and an interior guarded counter"
            )
        extras = [job["d3d12_queue"]]
        files.extend(names)
    extra_allocations, extra_views = directx_resources.views(
        extras, len(allocations), queue=queue
    )
    allocations += extra_allocations
    encoded += extra_views
    parts = [struct.pack("<II", D3D12_REQUEST, len(allocations))]
    for allocation in allocations:
        parts += [struct.pack("<Q", len(allocation)), allocation]
    parts += [
        struct.pack("<IQ", 1, len(shader)),
        shader,
        struct.pack("<4I", _groups(job), 1, 1, len(encoded)),
        *encoded,
    ]
    return b"".join(parts), files, [len(allocation) for allocation in allocations]


def d3d12_readbacks(payload, sizes):
    """Decode the worker's readbacks: every allocation's final contents, in request order."""
    version, count = struct.unpack_from("<II", payload)
    if version != D3D12_READBACKS or count != len(sizes):
        raise RuntimeError("The D3D12 worker returned an incompatible readback")
    offset, results = 8, []
    for expected in sizes:
        _, size = struct.unpack_from("<QQ", payload, offset)
        offset += 16
        if size != expected or offset + size > len(payload):
            raise RuntimeError("The D3D12 worker returned a truncated readback")
        results.append(payload[offset : offset + size])
        offset += size
    if offset != len(payload):
        raise RuntimeError("The D3D12 worker returned trailing readback data")
    return results


def d3d12_loaded_libraries(payload):
    """Map each library the worker observed after creating its device to the path it was loaded from."""
    version, _, count = struct.unpack_from("<III", payload)
    if version != D3D12_IDENTITY or count != len(D3D12_LIBRARIES):
        raise RuntimeError("The D3D12 worker reported an incompatible runtime identity")
    offset, paths = 12, {}
    for name in D3D12_LIBRARIES:
        loaded, _, length = struct.unpack_from("<III", payload, offset)
        offset += 12
        path = payload[offset : offset + 2 * length].decode("utf-16-le")
        offset += 2 * length
        paths[name] = path if loaded and path else None
    return paths


def execute_d3d12(job):
    """Run the DXIL through CrossTL's Direct3D 12 buffer-view worker on the software adapter.

    The worker builds a root signature with one descriptor table per view at the register the artifact declares,
    so raw, structured and constant-buffer views each get the descriptor HLSL requires. The runtime provisions the
    worker once per run and names it in ``CROSSTL_CONFORMANCE_D3D12_WORKER``.
    """
    _, device = _d3d12_software_device()
    _expect(job, device.name)
    worker = os.environ.get("CROSSTL_CONFORMANCE_D3D12_WORKER")
    if not worker:
        raise RuntimeError("CROSSTL_CONFORMANCE_D3D12_WORKER names no D3D12 worker")
    directory = Path(job["directory"])
    payload, files, sizes = d3d12_request(job, Path(job["binary"]).read_bytes())
    request, output = directory / "d3d12-request.bin", directory / "d3d12-readbacks.bin"
    request.write_bytes(payload)
    identity = (
        device.name,
        int(device.is_hardware),
        device.vendor_id,
        device.dedicated_video_memory,
        device.dedicated_system_memory,
        device.shared_system_memory,
    )
    timeout = job.get("timeout", D3D12_TIMEOUT)
    result = run([worker, request, output, *identity], timeout=timeout)
    log = "\n".join(
        line
        for line in result.log.splitlines()
        if not line.startswith("CROSSTL_DIRECTX_PROGRESS")
    )
    if result.status == "timeout" or "GPU fence timeout" in log:
        raise ExecutionTimeout(f"The D3D12 dispatch exceeded {timeout} s")
    if result.returncode == 3 and log.startswith("unavailable D3D12 multisample UAV: "):
        raise RuntimeUnavailable(log.removeprefix("unavailable "))
    if "CreateComputePipelineState failed" in log:
        raise DriverRejected(log[-1500:])
    if result.status != "accepted" or not output.is_file():
        raise RuntimeError(f"D3D12 execution {result.status}: {log[-1500:]}")
    for filename, data in zip(files, d3d12_readbacks(output.read_bytes(), sizes)):
        (directory / filename).write_bytes(data)
    runtime = Path(f"{output}.runtime")
    libraries = (
        d3d12_loaded_libraries(runtime.read_bytes()) if runtime.is_file() else {}
    )
    return {
        "runtime": job["runtime"],
        "device": _warp_identity(job, device.name, libraries.get("d3d10warp.dll")),
    }
