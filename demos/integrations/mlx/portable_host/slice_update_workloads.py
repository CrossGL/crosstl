"""Numerical and storage checks for unchanged MLX slice-update operations."""

import operator

from demos.integrations.mlx.portable_host import padding_workloads as copies
from demos.integrations.mlx.portable_host.binary_workloads import mlx_operand
from demos.integrations.mlx.portable_host.runtime import (
    BOOLEAN_GUARD,
    COPY_GUARD,
    DISPATCH_VERSION,
    wire_value,
)

METHODS = {"sum": "add", "prod": "multiply", "min": "minimum", "max": "maximum"}
LAYOUTS = (
    "matrix",
    "transpose",
    "reverse",
    "reverse-update",
    "broadcast",
    "negative-destination",
    "empty-update",
    "alias",
    "negative-bounds",
    "clipped-stop",
    "singleton",
    "rank3",
    "special-storage",
)
# A full slice simplifies to a binary expression before the slice hook.
# Keep the matching proper subregion on the original slice-update path.
BOOLEAN_LAYOUTS = (
    "binary",
    "full",
    "odd-full",
    "odd-subregion",
    "strided-full",
    "scalar-left-false",
    "scalar-left-true",
    "scalar-right-false",
    "scalar-right-true",
)


def cases():
    for dtype in copies.STORAGE_DTYPES:
        for operation in METHODS:
            for layout in LAYOUTS:
                if layout == "special-storage" and dtype != "float32":
                    continue
                yield {"dtype": dtype, "operation": operation, "layout": layout}
        for layout in ("negative-bounds", "clipped-stop"):
            yield {"dtype": dtype, "operation": "replace", "layout": layout}
    for operation in METHODS:
        for layout in BOOLEAN_LAYOUTS:
            yield {"dtype": "bool_", "operation": operation, "layout": layout}


def _boolean_inputs(np, layout):
    # The first four words are the complete truth table in #2149.
    a = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=np.bool_)
    b = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1], dtype=np.bool_)
    if layout in ("binary", "full"):
        return a[:4], b[:4], (slice(None),)
    a, b = a.reshape(3, 3), b.reshape(3, 3)
    full = (slice(None), slice(None))
    if layout == "odd-subregion":
        region = (slice(1, 4), slice(1, 4))
        padded = np.zeros((5, 5), dtype=np.bool_)
        padded[::2, ::2] = True
        padded[region] = a
        return padded, b, region
    if layout == "strided-full":
        left = np.zeros((7, 8), dtype=np.bool_)[1::2, 1:7:2]
        right = np.ones((7, 8), dtype=np.bool_)[5::-2, 7:1:-2]
        left[:] = a
        right[:] = b
        return left, right, full
    if layout.startswith("scalar-left-"):
        return np.array(layout.endswith("-true")), b, full
    if layout.startswith("scalar-right-"):
        return a, np.array(layout.endswith("-true")), full
    return a, b, full


def inputs(np, case):
    dtype, layout = case["dtype"], case["layout"]
    if layout in BOOLEAN_LAYOUTS:
        return _boolean_inputs(np, layout)
    values = np.arange(24) % 9
    if dtype == "bool_":
        values = values % 2 == 0
    elif not dtype.startswith("uint"):
        values = values - 4
    base = values.astype(dtype).reshape(4, 6)
    if dtype == "float32":
        base = base / np.float32(4)
    if dtype in {"int64", "uint64"}:
        base = base + np.asarray(2**54, dtype=dtype)
    if layout == "transpose":
        base = base.reshape(6, 4).T
    elif layout == "reverse":
        base = base[::-1, ::-1]
    update = np.asarray([1, 0, 1, 1, 0, 1], dtype=dtype).reshape(2, 3)
    region = (slice(1, 4, 2), slice(1, 6, 2))
    if layout == "reverse-update":
        update = update[::-1, ::-1]
    elif layout == "broadcast":
        update = np.broadcast_to(update[:1, :1], (2, 3))
    elif layout == "negative-destination":
        region = (slice(3, 0, -2), slice(5, 0, -2))
    elif layout == "empty-update":
        region = (slice(1, 1), slice(1, 6, 2))
        update = update[:0]
    elif layout == "alias":
        if case["operation"] == "prod" and dtype in {"int64", "uint64"}:
            # Avoid signed overflow without losing wide-value cases elsewhere.
            base = (np.arange(24) % 9).astype(dtype).reshape(4, 6)
        update = base[:2, :3]
    elif layout == "negative-bounds":
        region = (slice(-3, -1), slice(-5, -1, 2))
        update = update[:, :2]
    elif layout == "clipped-stop":
        region = (slice(1, 100, 2), slice(-100, 100, 2))
    elif layout == "singleton":
        region = (slice(-1, None, -7), slice(1, 100, 7))
        update = update[:1, :1]
    elif layout == "rank3":
        base = base.reshape(2, 3, 4)
        update = update.reshape(2, 3, 1)
        region = (slice(None), slice(None), slice(1, 2))
    elif layout == "special-storage":
        # Only finite slots participate in arithmetic; all other words must survive.
        region = (slice(None), slice(1, 2))
        update = np.full((4, 1), 0.5, dtype="float32")
        words = [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x807FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
            0x7FC12345,
            0xFFC12345,
            0x7FA00001,
            0xFFA00001,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x3F800000,
        ]
        untouched = [i for i in range(base.size) if i % 6 != 1]
        base.view("uint32").reshape(-1)[untouched[: len(words)]] = words
    return base, update, region


def reference(np, case):
    base, update, region = inputs(np, case)
    if case["layout"] in BOOLEAN_LAYOUTS:
        truth = np.logical_or if case["operation"] in ("sum", "max") else np.logical_and
        if case["layout"] != "odd-subregion":
            return truth(base, update)
        result = base.copy()
        result[region] = truth(base[region], update)
        return result
    output = np.array(base, copy=True, order="C")
    if case["operation"] == "replace":
        output[region] = update
    else:
        fn = {"sum": np.add, "prod": np.multiply, "min": np.minimum, "max": np.maximum}
        output[region] = fn[case["operation"]](output[region], update)
    return output


def copy_event(np, target, source, output, strides, offset=0, preserve=False):
    dtype = source.dtype.name
    dtype = "bool_" if dtype == "bool" else dtype
    storage = dtype if dtype in {"bool_", "int64", "uint64"} else "uint32"
    info = copies.metadata(source, strides, offset, preserve, output)
    values = copies.words(np, output)
    guard = BOOLEAN_GUARD if storage == "bool_" else COPY_GUARD
    if storage == "bool_" and target != "metal":
        values, guard = list(map(int, values)), list(map(int, guard))
    return {
        "entry": f"ggn2_dynamic_copy{storage}{storage}",
        "target": target,
        "dispatchVersion": DISPATCH_VERSION,
        "threads": source.size,
        "workgroupSize": [1, 1, 1],
        "workgroupCount": info["workgroupCount"],
        "copyMetadata": info,
        "copyValues": values,
        "copyGuardWords": guard,
    }


def _binary_trace(np, target, operation, base, update, output):
    events = []
    for operand in (base, update):
        if not operand.flags.c_contiguous:
            dense = np.ascontiguousarray(operand)
            strides = [s // dense.itemsize for s in dense.strides]
            events.append(copy_event(np, target, operand, dense, strides))
    kernel = "sv_" if base.ndim == 0 else "vs_" if update.ndim == 0 else "vv_"
    entry = kernel + METHODS[operation].capitalize() + "bool_"
    events.append(
        {
            "entry": entry,
            "target": target,
            "dispatchVersion": DISPATCH_VERSION,
            "threads": output.size,
            "workgroupSize": [1, 1, 1],
            "workgroupCount": [output.size, 1, 1],
            "operandValues": {
                "a": base.astype(int).reshape(-1).tolist(),
                "b": update.astype(int).reshape(-1).tolist(),
            },
            "outputValues": output.astype(int).reshape(-1).tolist(),
        }
    )
    return events


def expected_trace(np, case, target):
    base, update, region = inputs(np, case)
    output = reference(np, case)
    if case["layout"] in BOOLEAN_LAYOUTS and case["layout"] != "odd-subregion":
        return _binary_trace(np, target, case["operation"], base, update, output)
    initial = np.array(base, copy=True, order="C")
    strides = [stride // base.itemsize for stride in initial.strides]
    events = [copy_event(np, target, base, initial, strides)]
    if not update.size:
        return events
    normalized = [part.indices(size) for part, size in zip(region, base.shape)]
    offset = sum(start * stride for (start, _, _), stride in zip(normalized, strides))
    destination = [stride * step for stride, (_, _, step) in zip(strides, normalized)]
    # MLX simplifies strides of singleton update axes to their direction.
    destination = [
        stride * (-1 if step < 0 and start > 0 else 1) if size == 1 else value
        for size, stride, (start, _, step), value in zip(
            update.shape, strides, normalized, destination
        )
    ]
    if case["operation"] == "replace":
        return events + [
            copy_event(np, target, update, output, destination, offset, True)
        ]
    if not update.flags.c_contiguous:
        dense = np.array(update, copy=True, order="C")
        events.append(
            copy_event(
                np, target, update, dense, [s // update.itemsize for s in dense.strides]
            )
        )
    values = [wire_value(value) for value in output.reshape(-1).tolist()]
    guard = COPY_GUARD
    if case["dtype"] == "float32":
        guard = np.asarray(COPY_GUARD, dtype="uint32").view("float32").tolist()
    elif case["dtype"] == "bool_":
        guard = BOOLEAN_GUARD
        if target != "metal":
            values, guard = list(map(int, values)), list(map(int, guard))
    events.append(
        {
            "entry": "slice_update_" + case["operation"] + case["dtype"],
            "target": target,
            "dispatchVersion": DISPATCH_VERSION,
            "threads": update.size,
            "workgroupSize": [1, 1, 1],
            "workgroupCount": [update.size, 1, 1],
            "sliceUpdateValues": values,
            "sliceUpdateGuardValues": guard,
            **(
                {
                    "sliceUpdateStorageWords": (
                        output.view("uint32").reshape(-1).tolist()
                    ),
                    "sliceUpdateGuardWords": list(COPY_GUARD),
                }
                if case["dtype"] == "float32"
                else {}
            ),
            "sliceUpdateMetadata": {
                "shape": list(update.shape),
                "destinationStrides": destination,
                "destinationOffset": offset,
                "destinationCount": output.size,
            },
        }
    )
    return events


def validate(records, trace, *, native):
    import numpy as np

    required = list(cases())
    if len(records) != len(required):
        raise ValueError("Slice update case coverage is incomplete")
    cursor = 0
    for record, case in zip(records, required):
        label = f"{case['operation']} {case['dtype']} {case['layout']}"
        base, update, _ = inputs(np, case)
        expected = reference(np, case)
        events = []
        if native:
            if cursor >= len(trace) or trace[cursor].get("target") not in {
                "metal",
                "opengl",
                "directx",
            }:
                raise ValueError(f"Slice update native trace is incomplete for {label}")
            events = expected_trace(np, case, trace[cursor]["target"])
        if (
            any(record.get(key) != value for key, value in case.items())
            or record.get("inputPayloads")
            != [copies.payload(np, item) for item in (base, update)]
            or record.get("inputUnchanged") is not True
            or record.get("resultPayload") != copies.payload(np, expected)
            or record.get("resultShape") != list(expected.shape)
            or record.get("resultDtype") != expected.dtype.name
            or type(record.get("dispatchCount")) is not int
            or record["dispatchCount"] != len(events)
        ):
            raise ValueError(
                f"Slice update result, input or dispatch count differs for {label}"
            )
        for expected_event, actual in zip(events, trace[cursor:]):
            for key, wanted in expected_event.items():
                got = actual.get(key)
                if (
                    got != wanted
                    or (
                        key == "operandValues"
                        and any(
                            type(word) is not int
                            for words in got.values()
                            for word in words
                        )
                    )
                    or (
                        key.endswith(("Values", "Words"))
                        and any(type(a) is not type(b) for a, b in zip(got, wanted))
                    )
                    or (
                        case["dtype"] == "float32"
                        and key in {"sliceUpdateValues", "sliceUpdateGuardValues"}
                        and np.asarray(got, dtype="float32").tobytes()
                        != np.asarray(wanted, dtype="float32").tobytes()
                    )
                ):
                    raise ValueError(
                        f"Slice update native evidence differs: {key} for {label}"
                    )
        cursor += len(events)
        if cursor > len(trace):
            raise ValueError(f"Slice update native trace is incomplete for {label}")
    if cursor != len(trace):
        raise ValueError("Slice update trace contains unexpected dispatches")


def run(mx, np, host, save):
    records = []
    for case in cases():
        base, value, region = inputs(np, case)
        operand = mlx_operand(mx, np, base)
        update = (
            operand[:2, :3] if case["layout"] == "alias" else mlx_operand(mx, np, value)
        )
        start = host.dispatch_count if host else 0
        if case["layout"] == "binary" or case["layout"].startswith("scalar-left-"):
            fn = {
                "sum": operator.add,
                "prod": operator.mul,
                "min": mx.minimum,
                "max": mx.maximum,
            }
            result = fn[case["operation"]](operand, update)
        elif case["operation"] == "replace":
            result = mx.array(operand)
            result[region] = update
        else:
            result = getattr(operand.at[region], METHODS[case["operation"]])(update)
        actual = np.array(result)
        records.append(
            {
                **case,
                "inputPayloads": [copies.payload(np, item) for item in (base, value)],
                "inputUnchanged": (
                    copies.payload(np, np.array(operand)) == copies.payload(np, base)
                    and copies.payload(np, np.array(update))
                    == copies.payload(np, value)
                ),
                "resultPayload": copies.payload(np, actual),
                "resultShape": list(actual.shape),
                "resultDtype": actual.dtype.name,
                "dispatchCount": host.dispatch_count - start if host else 0,
            }
        )
        save(records)
    return records
