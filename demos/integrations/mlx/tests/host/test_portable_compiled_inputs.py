"""OpenGL storage binding limits on wide compiled MLX tapes."""

import copy
import hashlib
import json
import re
import struct

import pytest

from demos.integrations.mlx.portable_host import compiled_inputs as packing
from demos.integrations.mlx.portable_host import compiled_layout as layout
from demos.integrations.mlx.portable_host import compiled_packages as packages
from demos.integrations.mlx.portable_host.compiled_evidence import audit_packed_inputs


def kernel(types=("float",) * 15, *, strided=False):
    kind = "strided_2" if strided else "contiguous"
    entry = f"compiled_0123456789abcdef_{kind}"
    names = ["A", "AA", *"BCDEFGHIJKLMNOPQRSTUVWX"][: len(types)]
    arguments = [f"device const {dtype}* {name}" for name, dtype in zip(names, types)]
    if strided:
        arguments.append("constant const int64_t* in_strides")
    arguments.append("device float* Z")
    arguments.append(
        "constant const int* output_shape" if strided else "constant const uint& size"
    )
    header = "".join(
        f"    {declaration} [[buffer({slot})]],\n"
        for slot, declaration in enumerate(arguments)
    )
    reads = []
    for i, (name, dtype) in enumerate(zip(names, types)):
        index = "index" if i else "0"
        if strided and i:
            index = f"index_{name}"
            reads.append(
                f"  uint {index} = elem_to_loc_2<uint>({{pos.x, pos.y}}, in_strides + {2*(i-1)});"
            )
        reads.append(f"  {dtype} tmp_{name} = {name}[{index}];")
    source = layout.PREAMBLE + f"""[[host_name("{entry}")]]
[[kernel]] void {entry}(
{header}    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {{
  constexpr int N_ = 1;
  uint index = pos.x + grid.x * pos.y;
{chr(10).join(reads)}
  float tmp_Z = Add()(tmp_A, tmp_AA);
  Z[index] = tmp_Z;
}}
"""
    return entry, source, layout.parse(entry, source)


@pytest.mark.parametrize("target,n", [("opengl", 14), ("metal", 20), ("directx", 20)])
def test_no_extra_binding_on_narrow_or_other_targets(target, n):
    entry, source, parameters = kernel(("float",) * n)
    assert packing.translation_source(target, entry, source) == source
    assert packing.groups(target, parameters) == ()
    operands = {"A": [1]}
    assert packing.uploads(target, parameters, operands) is operands


@pytest.mark.parametrize("strided", [False, True])
def test_only_enough_inputs_to_fit_are_shared(strided):
    entry, source, parameters = kernel(("float",) * 20, strided=strided)
    lowered = packing.translation_source("opengl", entry, source)
    assert [int(n) for n in re.findall(r"buffer\((\d+)\)", lowered)] == list(range(16))
    assert "device float* Z [[buffer(13)]]" in lowered
    assert "device const uint32_t* crosstl_offsets [[buffer(15)]]" in lowered
    assert "tmp_A = A[0]" in lowered
    assert (
        "tmp_AA = A[crosstl_offsets[0] + " + ("index_AA" if strided else "index") + "];"
        in lowered
    )
    assert "device const float* AA " not in lowered
    assert "device const float* S " in lowered
    assert layout.strided_inputs(source) == layout.strided_inputs(lowered)
    assert layout.operations(source) == layout.operations(lowered)
    assert len(packing.groups("opengl", parameters)[0]) == (9 if strided else 8)


def test_offset_table_is_in_elements_and_restarts_for_each_type():
    types = ("float",) * 6 + ("float16_t",) * 6 + ("int32_t",) * 4 + ("uint32_t",) * 4
    entry, source, parameters = kernel(types)
    groups = packing.groups("opengl", parameters)
    assert groups == (("A", "AA", "B", "C", "D", "E"), ("F", "G", "H"))
    lowered = packing.translation_source("opengl", entry, source)
    assert "tmp_G = F[crosstl_offsets[5] + index]" in lowered
    assert "tmp_H = F[crosstl_offsets[6] + index]" in lowered
    for n in (2, 7):
        inputs = {
            name: [i] * n
            for i, (name, _, output) in enumerate(parameters)
            if not output
        }
        inputs.update(A=[19], size=[n])
        before = copy.deepcopy(inputs)
        packed = packing.uploads("opengl", parameters, inputs)
        assert packed[packing.OFFSETS] == [1 + n * j for j in range(5)] + [n, 2 * n]
        for group in groups:
            assert packed[group[0]] == [word for name in group for word in before[name]]
            assert not set(group[1:]) & packed.keys()
        assert packed["size"] == [n]
        assert inputs == before


@pytest.mark.parametrize(
    "old, replacement",
    [
        ("A[0]", "A[1]"),
        ("AA[index]", "AA[index_B]"),
        ("AA[index]", "AA[index] + AA[0]"),
        ("AA[index]", "AA[index] + A[0]"),
        ("tmp_B =", "tmp_other ="),
        ("uint index =", "uint crosstl_offsets ="),
    ],
)
def test_unrecognized_input_access_is_refused(old, replacement):
    entry, source, _ = kernel()
    with pytest.raises(ValueError, match="recognized load|already in use"):
        packing.translation_source("opengl", entry, source.replace(old, replacement))


def test_scalar_loads_and_strided_views_use_their_own_offsets():
    entry, source, _ = kernel(strided=True)
    with pytest.raises(ValueError, match="recognized load"):
        packing.translation_source(
            "opengl", entry, source.replace("AA[index_AA]", "AA[0]")
        )
    entry, source, _ = kernel()
    lowered = packing.translation_source(
        "opengl", entry, source.replace("AA[index]", "AA[0]")
    )
    assert "tmp_AA = A[crosstl_offsets[0]];" in lowered


def test_too_many_elements_rejected_before_upload(monkeypatch):
    _, _, parameters = kernel()
    monkeypatch.setattr(layout, "MAX_ELEMENTS", 4)
    with pytest.raises(ValueError, match="index range"):
        packing.uploads("opengl", parameters, {"A": [0], "AA": [1, 2], "B": [3, 4]})


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_package_uses_original_tape_and_validates_lowered_source(
    tmp_path, monkeypatch, target
):
    entry, source, _ = kernel()
    lowered = packages.translation_source(target, entry, source)
    original = hashlib.sha256(source.encode()).hexdigest()
    digest = hashlib.sha256(lowered.encode()).hexdigest()
    assert original != digest
    identity = {"entry": entry, "sourceHash": original}
    (tmp_path / packages.SOURCE_FILE).write_text(source, encoding="utf-8")
    cache = packages.CompiledPackageCache(tmp_path, tmp_path, target)
    descriptor = {
        "source": {"hash": {"algorithm": "sha256", "value": digest}},
        "target": target,
        "stage": "compute",
    }
    loader = {"success": True, "loadUnits": [{"entryPoint": {"source": entry}}]}
    monkeypatch.setattr(packages, "build_runtime_loader_manifest", lambda path: loader)
    monkeypatch.setattr(
        packages, "build_native_loader_abi_descriptor", lambda manifest: descriptor
    )
    index = tmp_path / "index.json"
    record = {"identity": identity, "descriptor": descriptor}
    index.write_text(json.dumps(record))
    assert cache._load(tmp_path, identity)[0] == descriptor
    # A manifest and descriptor agreeing on the wrong source must still fail.
    descriptor["source"]["hash"]["value"] = original
    index.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="descriptor"):
        cache._load(tmp_path, identity)
    (tmp_path / packages.SOURCE_FILE).write_text(lowered, encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        cache._load(tmp_path, identity)


def test_audit_checks_the_real_upload_and_offsets_against_each_operand():
    _, _, parameters = kernel()
    operands = {name: [i] for i, (name, _, out) in enumerate(parameters) if not out}
    operands.update(AA=[0x80000000, 0x7FC01234], size=[2])
    # A single scalar followed by the two words from AA and the word from B.
    physical = dict(operands)
    physical["A"] = [0, 0x80000000, 0x7FC01234, 2]
    del physical["AA"], physical["B"]
    physical["crosstl_offsets"] = [1, 3]
    observations, buffers, bindings = {}, {}, []
    for name, words in physical.items():
        binding = name + "Buffer"
        bindings.append(
            {"name": binding, "provenance": {"sourceResource": {"parameter": name}}}
        )
        payload = struct.pack(f"<{len(words)}I", *words)
        digest = hashlib.sha256(payload).hexdigest()
        integer = name in {"size", "crosstl_offsets"}
        snapshot = {
            "dtype": "uint32" if integer else "float32",
            "shape": [len(words)],
            "encoding": None if integer else "ieee754-binary32",
            "elementCount": len(words),
            "sizeBytes": len(payload),
            "sha256": digest,
        }
        buffers[binding] = {"uploadSnapshot": snapshot.copy()}
        observations[binding] = {
            "uploadSnapshot": snapshot,
            "unchanged": True,
            "observedSHA256": digest,
            "observedBytes": payload.hex(),
        }
    event = {
        "target": "opengl",
        "operandValues": operands,
        "details": {"inputObservations": observations, "request": {"buffers": buffers}},
    }
    descriptor = {"bindings": bindings}
    audit_packed_inputs(event, descriptor, parameters)
    for fault in (
        lambda e: e["operandValues"]["AA"].reverse(),
        lambda e: e["operandValues"].pop("B"),
        lambda e: e["details"]["inputObservations"].pop("crosstl_offsetsBuffer"),
        lambda e: e["details"]["inputObservations"]["ABuffer"].update(unchanged=False),
        lambda e: e["details"]["inputObservations"]["crosstl_offsetsBuffer"].update(
            observedBytes="00" * 8
        ),
        lambda e: e["details"]["request"]["buffers"]["ABuffer"][
            "uploadSnapshot"
        ].update(shape=[2, 2]),
    ):
        bad = copy.deepcopy(event)
        fault(bad)
        with pytest.raises(ValueError, match="Compiled"):
            audit_packed_inputs(bad, descriptor, parameters)


@pytest.mark.parametrize("damage_tail", [False, True])
def test_audit_gets_each_wide_operand_before_compaction(
    tmp_path, monkeypatch, damage_tail
):
    import ctypes
    from types import SimpleNamespace

    from demos.integrations.mlx.portable_host import compiled_dispatch, runtime
    from demos.integrations.mlx.portable_host.trace_records import (
        COMPACT_TRACE_LIMIT,
        compact_trace_values,
    )
    from demos.integrations.mlx.tests.host.test_portable_compiled import (
        native_buffers,
        physical_layout,
    )

    entry, source, parameters = kernel()
    n = COMPACT_TRACE_LIMIT + 1
    operands = {
        name: [i] * n for i, (name, _, output) in enumerate(parameters) if not output
    }
    operands.update(A=[0], size=[n], AA=[0x3F800000] * n)
    memory, buffers = native_buffers(parameters, dict(operands, Z=[0] * n))
    encoded = ctypes.create_string_buffer(source.encode())
    buffers.append(
        runtime.Buffer(
            b"kernel_source", b"utf8", ctypes.addressof(encoded), len(source), 0
        )
    )
    bindings = [
        {
            "name": name,
            "access": "read_write" if name == "Z" else "read",
            "provenance": {"sourceResource": {"parameter": name}},
            "scalarLayout": physical_layout(
                "opengl", "uint32" if name in ("size", "crosstl_offsets") else "float32"
            ),
        }
        for name in [*operands, "Z", "crosstl_offsets"]
        if name not in ("AA", "B")
    ]
    descriptor = {"bindings": bindings, "artifact": {}}
    audited = []

    def audit(event, line):
        assert event["operandValues"] == operands
        assert event["outputValues"]["Z"] == operands["AA"]
        audited.append(event["sourceHash"])
        return json.dumps(compact_trace_values(event)) + "\n"

    host = SimpleNamespace(
        target="opengl",
        compiled=SimpleNamespace(get=lambda *_: (descriptor, tmp_path)),
        trace=tmp_path / "trace",
        dispatch_count=0,
        trace_values=False,
        trace_audit=audit,
    )

    def request(descriptor, directory, inputs, outputs, execution, **kwargs):
        assert set(kwargs["observe_inputs"]) == set(inputs) - {"Z"}
        assert inputs["A"]["values"] == [0] + operands["AA"] + operands["B"]
        assert inputs["crosstl_offsets"]["values"] == [1, n + 1]
        return inputs["Z"]

    def execute(host, output):
        output["values"][:n] = operands["AA"]
        if damage_tail:
            output["values"][-1] ^= 1
        return SimpleNamespace(status="ok", outputs={"Z": output}, details={})

    monkeypatch.setattr(
        compiled_dispatch, "build_native_loader_dispatch_request", request
    )
    monkeypatch.setattr(compiled_dispatch, "execute", execute)
    launch = runtime.Launch((n, 1, 1), (1, 1, 1))
    args = (
        host,
        entry,
        (runtime.Buffer * len(buffers))(*buffers),
        len(buffers),
        n,
        launch,
    )
    if damage_tail:
        with pytest.raises(RuntimeError, match="guard"):
            compiled_dispatch.dispatch(*args)
        assert not any(memory["Z"]) and not audited and host.dispatch_count == 0
        return
    compiled_dispatch.dispatch(*args)
    assert list(memory["Z"]) == operands["AA"]
    assert audited == [hashlib.sha256(source.encode()).hexdigest()]
    assert (
        json.loads(host.trace.read_text())["operandValues"]["AA"]["compactedValues"][
            "length"
        ]
        == n
    )
