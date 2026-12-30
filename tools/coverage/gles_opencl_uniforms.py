"""Independent values for the direct ES and OpenCL uniform probes."""

from __future__ import annotations

from . import gles_opencl_uniform_layout as layout
from . import webgl_uniforms

GROUPS = {
    "uniform-array": "StorageClass.Uniform OpTypeArray Decoration.ArrayStride",
    "uniform-bool": "StorageClass.Uniform OpINotEqual",
    "uniform-buffer": "StorageClass.Uniform",
    "uniform-cbuffer-vector": "StorageClass.Uniform Decoration.Offset",
    "uniform-in-helper": "OpFunctionCall StorageClass.Uniform",
    "uniform-integer": "StorageClass.Uniform OpShiftRightArithmetic",
    "uniform-integer-vector": (
        "StorageClass.Uniform OpTypeVector OpShiftRightArithmetic"
    ),
    "uniform-members": "StorageClass.Uniform Decoration.Offset",
    "uniform-metal-vector": "StorageClass.Uniform Decoration.Offset",
    "uniform-std140-array": "StorageClass.Uniform Decoration.ArrayStride",
    "uniform-std140-vector": "StorageClass.Uniform Decoration.Offset",
    "uniform-struct": "StorageClass.Uniform OpTypeStruct Decoration.Offset",
    "uniform-struct-array": "StorageClass.Uniform OpTypeStruct Decoration.ArrayStride",
    "uniform-struct-copy": "StorageClass.Uniform OpTypeStruct OpCompositeExtract",
    "uniform-unsigned": "StorageClass.Uniform OpShiftRightLogical",
    "uniform-vector": "StorageClass.Uniform OpTypeVector",
    "uniform-vector-array": "StorageClass.Uniform OpTypeArray OpTypeVector",
    "uniform-vector-packing": "StorageClass.Uniform Decoration.Offset",
}

# Cover the Boolean truth table and exercise both sides of the signed
# shifts. In row 8 the high bytes of x, y, z and w are all distinct.
_RECORDS = (8, 1, 6, 15)
UPLOADS = len(_RECORDS)


def inputs(name):
    return tuple(webgl_uniforms.inputs(name))


def _arguments(name, block, from_es):
    # A by-value scalar occupies four bytes. A std140 uniform block
    # occupies a full 16-byte slot even when it contains just that scalar.
    if not from_es and name == "uniform-vector-packing":
        # A native OpenCL float3 occupies all sixteen bytes. The scalar
        # follows it in the next slot of the translated register array.
        block = block[:12] + b"\xad" * 4 + block[12:]
    size = 4 if len(block) == 4 else (len(block) + 15) // 16 * 16
    argument = block.ljust(size, b"\xac")
    return argument, argument.ljust(16, b"\xa5")


def samples(name, from_es):
    """Four fresh by-value and std140 uploads with the same logical data."""
    import numpy as np

    from . import execution, opencl_compute

    lane = np.arange(execution.THREADS, dtype=np.int32)
    x = ((lane * 13 % 64) * 0.125 - 3.9375).astype(np.float32)
    data = {"iin": lane, "fin": x}
    buffers = [data[key] for key in inputs(name)]
    initial = np.full(
        execution.THREADS + opencl_compute._GUARD_WORDS, execution._UNWRITTEN, np.uint32
    )
    arguments, blocks, expected = [], [], []
    for record in _RECORDS:
        results = [
            webgl_uniforms.sample(name, record, i, float(value))
            for i, value in enumerate(x)
        ]
        argument, block = _arguments(name, results[0][0], from_es)
        arguments.append(argument)
        blocks.append(block)
        expected.extend(v for _, v in results)
    return (
        buffers,
        initial,
        arguments,
        blocks,
        np.array(expected, np.float32).view(np.uint32),
    )


def cl_launch(queue, source, name, *, native):
    """Keep all four results, guarding each allocation independently."""
    import numpy as np

    from . import opencl_compute

    buffers, initial, arguments, _, _ = samples(name, not native)
    reads = []
    for argument in arguments:
        words = opencl_compute._dispatch(
            queue, source, buffers, initial, by_value=argument
        )
        if words is None:
            return None
        reads.append(words)
    return np.concatenate(reads)


def es_launch(job, version):
    from . import execution, gles_compute

    name, native = job["feature"], job.get("native", False)
    if (
        job.get("wide")
        or job["first_binding"] != 0
        or job["output"] != "float"
        or tuple(job["inputs"]) != inputs(name)
    ):
        return {"unrun": "unverified ES uniform or storage layout"}
    source = job["opencl_pair"]
    valid = layout.es(source, name, native=native)
    if valid is None:
        return {"unrun": "unverified ES uniform indexing or interface"}
    if not valid:
        return {"version": version, "wrong": execution.REBOUND}
    try:
        import moderngl
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    buffers, initial, _, blocks, _ = samples(name, native)
    try:
        reads, _ = gles_compute._readbacks(
            moderngl.get_context(),
            source,
            [a.tobytes() for a in buffers],
            initial.tobytes(),
            blocks,
            expected_size=len(blocks[0]),
            uniform_binding=layout.binding(name, native),
        )
    except gles_compute._UniformMismatch as error:
        return {"version": version, "wrong": execution.REBOUND, "log": str(error)}
    except (RuntimeError, moderngl.Error) as error:
        return {"unrun": str(error)}
    words = []
    if len(reads) != UPLOADS:
        return {"unrun": "incomplete ES uniform readback"}
    for data, changed in reads:
        if len(data) != initial.nbytes:
            return {"unrun": "incomplete ES uniform readback"}
        actual = np.frombuffer(data, np.uint32)
        if changed or not np.array_equal(
            actual[execution.THREADS :], initial[execution.THREADS :]
        ):
            return {"version": version, "wrong": execution._BROKEN["memory-corruption"]}
        words.extend(actual[: execution.THREADS].tolist())
    return {"version": version, "words": words}
