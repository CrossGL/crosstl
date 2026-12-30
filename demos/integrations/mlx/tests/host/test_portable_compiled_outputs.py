"""Shared OpenGL output bindings of fused MLX tapes."""

import ctypes
from types import SimpleNamespace

import pytest

from demos.integrations.mlx.portable_host import compiled_dispatch
from demos.integrations.mlx.portable_host import compiled_inputs as packing
from demos.integrations.mlx.portable_host import compiled_layout, runtime
from demos.integrations.mlx.portable_host.element_storage import GUARD_COUNT
from demos.integrations.mlx.tests.host.test_portable_compiled import (
    native_buffers,
    physical_layout,
)

OUTPUTS = "BCDEFGHIJKLMNOPQ"


def wide_kernel(strided=False):
    variant = "strided_2" if strided else "contiguous"
    entry = f"compiled_0123456789abcdef_{variant}"
    args = ["device const float* A"]
    if strided:
        args.append("constant const int64_t* in_strides")
    args.extend(f"device float* {name}" for name in OUTPUTS)
    args.append(
        "constant const int* output_shape" if strided else "constant const uint& size"
    )
    header = "".join(f"    {arg} [[buffer({i})]],\n" for i, arg in enumerate(args))
    stores = "".join(f"  {name}[index] = tmp_{name};\n" for name in OUTPUTS)
    ops = "".join(
        f"  float tmp_{name} = Add()(tmp_{prev}, tmp_A);\n"
        for name, prev in zip(OUTPUTS, "A" + OUTPUTS[:-1])
    )
    read = (
        "  uint index_A = elem_to_loc_2<uint>({pos.x, pos.y}, in_strides + 0);\n"
        "  float tmp_A = A[index_A];"
        if strided
        else "  float tmp_A = A[index];"
    )
    source = compiled_layout.PREAMBLE + f"""[[host_name("{entry}")]]
[[kernel]] void {entry}(
{header}    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {{
  constexpr int N_ = 1;
  uint index = pos.x + grid.x * pos.y;
{read}
{ops}{stores}}}
"""
    return entry, source, compiled_layout.parse(entry, source)


@pytest.mark.parametrize("strided", [False, True])
def test_output_offsets_include_the_guard_after_each_logical_result(strided):
    entry, source, params = wide_kernel(strided)
    packed = "BCDEF" if strided else "BCDE"
    lowered = packing.translation_source("opengl", entry, source)
    assert lowered.count("[[buffer(") == 16
    assert "B[index] = tmp_B;" in lowered
    assert "G[index] = tmp_G;" in lowered
    for i, name in enumerate(packed[1:]):
        assert f"B[crosstl_offsets[{i}] + index] = tmp_{name};" in lowered
        assert f"device float* {name} " not in lowered
    for n in (3, 7):
        values = {"A": [1] * (2 * n)}
        if strided:
            values.update(output_shape=[2, n], in_strides=[n, 1])
        else:
            values.update(size=[2 * n])
        uploads = packing.uploads("opengl", params, values)
        assert uploads[packing.OFFSETS] == [
            i * (2 * n + GUARD_COUNT) for i in range(1, len(packed))
        ]
    for target in ("directx", "metal"):
        assert packing.translation_source(target, entry, source) == source


def test_packed_inputs_and_outputs_do_not_share_storage_or_offsets():
    params = [(s, "float32", 0) for s in "ABCDEFGH"]
    params += [(s, "float32", 1) for s in "IJKLMNOP"]
    params += [(s, "int32", 1) for s in "QRSTUVWX"]
    params += [("size", "uint32", 0)]
    assert packing.groups("opengl", params) == (tuple("ABCDEFGH"), tuple("IJKL"))
    values = {s: [1, 2] for s in "ABCDEFGH"}
    physical = packing.uploads("opengl", params, dict(values, size=[2]))
    assert physical["A"] == [1, 2] * 8
    assert physical[packing.OFFSETS] == [
        *range(2, 16, 2),
        *(i * (2 + GUARD_COUNT) for i in range(1, 4)),
    ]


@pytest.mark.parametrize(
    "store",
    [
        "",
        "C[0] = tmp_C;",
        "C[index] = tmp_B;",
        "C[index] = tmp_C;\n  C[index] = tmp_C;",
    ],
)
def test_output_must_have_one_exact_store(store):
    entry, source, _ = wide_kernel()
    with pytest.raises(ValueError, match="recognized store"):
        packing.translation_source(
            "opengl", entry, source.replace("C[index] = tmp_C;", store)
        )


def test_guard_overflow_is_refused_before_output_allocation(monkeypatch):
    _, _, params = wide_kernel()
    monkeypatch.setattr(compiled_layout, "MAX_ELEMENTS", (2 + GUARD_COUNT) * 4 - 1)
    with pytest.raises(ValueError, match="output exceeds"):
        packing.uploads("opengl", params, {"A": [1, 2], "size": [2]})


@pytest.mark.parametrize("bad_tail", [None, 0, 1, 2, 3])
def test_each_output_is_guarded_and_committed_separately(
    tmp_path, monkeypatch, bad_tail
):
    entry, source, params = wide_kernel()
    n = 3
    values = {name: [0] * n for name in OUTPUTS}
    memory, buffers = native_buffers(params, dict(values, A=[1, 2, 3], size=[n]))
    encoded = ctypes.create_string_buffer(source.encode())
    buffers.append(
        runtime.Buffer(
            b"kernel_source", b"utf8", ctypes.addressof(encoded), len(source), 0
        )
    )
    bindings = [
        {
            "name": name,
            "access": "read_write" if name in OUTPUTS else "read",
            "provenance": {"sourceResource": {"parameter": name}},
            "scalarLayout": physical_layout(
                "opengl", "uint32" if name in ("size", packing.OFFSETS) else "float32"
            ),
        }
        for name in ["A", "B", *OUTPUTS[4:], "size", packing.OFFSETS]
    ]
    descriptor = {"bindings": bindings, "artifact": {}}
    host = SimpleNamespace(
        target="opengl",
        compiled=SimpleNamespace(get=lambda *_: (descriptor, tmp_path)),
        dispatch_count=0,
    )
    events = []
    results = {name: [i, i + 1, i + 2] for i, name in enumerate(OUTPUTS, 1)}
    stride = n + GUARD_COUNT

    def request(descriptor, directory, inputs, outputs, execution, **kwargs):
        assert len(inputs) == 16
        assert set(kwargs["observe_inputs"]) == {"A", "size", packing.OFFSETS}
        assert inputs[packing.OFFSETS]["values"] == [stride, 2 * stride, 3 * stride]
        return {name: inputs[name] for name in outputs}

    def execute(host, destinations):
        for i, name in enumerate(OUTPUTS):
            words = destinations["B" if i < 4 else name]["values"]
            start = i * stride if i < 4 else 0
            words[start : start + n] = results[name]
        if bad_tail is not None:
            destinations["B"]["values"][bad_tail * stride + n] ^= 1
        return SimpleNamespace(status="ok", outputs=destinations, details={})

    monkeypatch.setattr(
        compiled_dispatch, "build_native_loader_dispatch_request", request
    )
    monkeypatch.setattr(compiled_dispatch, "execute", execute)
    monkeypatch.setattr(
        compiled_dispatch,
        "write_trace",
        lambda host, event, prepared: events.append(event),
    )
    args = (
        host,
        entry,
        (runtime.Buffer * len(buffers))(*buffers),
        len(buffers),
        n,
        runtime.Launch((n, 1, 1), (1, 1, 1)),
    )
    if bad_tail is not None:
        with pytest.raises(RuntimeError, match="guard"):
            compiled_dispatch.dispatch(*args)
        assert all(not any(memory[name]) for name in OUTPUTS)
        assert not events and host.dispatch_count == 0
        return
    compiled_dispatch.dispatch(*args)
    assert host.dispatch_count == 1
    assert {name: list(memory[name]) for name in OUTPUTS} == results
    assert events[0]["outputValues"] == results
    assert set(events[0]["outputHashes"]) == set(OUTPUTS)
