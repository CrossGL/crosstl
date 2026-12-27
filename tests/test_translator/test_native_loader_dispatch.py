import copy
import hashlib
import json

import pytest

from crosstl.project.native_loader_abi import (
    NATIVE_LOADER_ABI_KIND,
    NATIVE_LOADER_ABI_VERSION,
)
from crosstl.project.native_loader_dispatch import (
    NativeLoaderDispatchError,
    build_native_loader_dispatch_request,
)
from crosstl.project.runtime_verification import (
    PASSED,
    RuntimeAllocationView,
    RuntimeDispatchGeometry,
    RuntimeExecutionRequest,
    RuntimeValue,
    compare_runtime_outputs,
    prepare_runtime_execution,
)


def _write_descriptor(
    tmp_path,
    target="directx",
    *,
    constants=None,
    artifact_format=None,
    artifact_bytes=None,
):
    entry_point = "CSMain" if target == "directx" else "main"
    source_format = "HLSL source" if target == "directx" else "GLSL source"
    if artifact_format is None:
        artifact_format = source_format
    if artifact_bytes is None:
        artifact_bytes = (
            b"[numthreads(64, 1, 1)] void CSMain() {}\n"
            if target == "directx"
            else b"#version 430\nlayout(local_size_x = 64) in;\nvoid main() {}\n"
        )
    extension = {
        "HLSL source": "hlsl",
        "DXIL binary": "dxil",
        "GLSL source": "comp",
        "SPIR-V binary": "spv",
    }.get(artifact_format, "bin")
    package_path = f"artifacts/{target}/copy.{extension}"
    artifact_path = tmp_path / package_path
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(artifact_bytes)
    layout = {
        "physicalType": "float",
        "elementType": "float32",
        "elementSizeBytes": 4,
        "elementStrideBytes": 4,
        "alignmentBytes": 4,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-structured-buffer" if target == "directx" else "std430",
        "runtimeSized": True,
    }
    input_namespace = "srv" if target == "directx" else "storage-buffer"
    output_namespace = "uav" if target == "directx" else "storage-buffer"
    bindings = [
        {
            "name": "input_values",
            "kind": "buffer",
            "type": "float[]",
            "namespace": input_namespace,
            "coordinates": {"set": 0, "binding": 0},
            "access": "read",
            "scalarLayout": copy.deepcopy(layout),
            "provenance": {"parameter": 0},
        },
        {
            "name": "output_values",
            "kind": "buffer",
            "type": "float[]",
            "namespace": output_namespace,
            "coordinates": {"set": 0, "binding": 1},
            "access": "write",
            "scalarLayout": copy.deepcopy(layout),
            "provenance": {"parameter": 1},
        },
    ]
    if constants is None:
        constants = [
            {
                "id": 3,
                "name": "vector_width",
                "dtype": "uint32",
                "required": True,
                "value": 4,
                "provenance": {"source": "dispatch-contract"},
            }
        ]
    return {
        "schemaVersion": NATIVE_LOADER_ABI_VERSION,
        "kind": NATIVE_LOADER_ABI_KIND,
        "abiVersion": NATIVE_LOADER_ABI_VERSION,
        "unitId": f"copy:{target}",
        "target": target,
        "stage": "compute",
        "entryPoint": {
            "name": entry_point,
            "stage": "compute",
            "executionConfig": {"workgroupSize": [64, 1, 1]},
            "provenance": {"sourceName": "copy_float32"},
        },
        "artifact": {
            "packagePath": package_path,
            "format": artifact_format,
            "hash": {
                "algorithm": "sha256",
                "value": hashlib.sha256(artifact_bytes).hexdigest(),
            },
            "sizeBytes": len(artifact_bytes),
        },
        "source": {
            "path": "kernels/copy.metal",
            "artifactPath": f"out/{target}/copy.{extension}",
            "backend": "metal",
            "hash": None,
            "remap": None,
        },
        "bindings": bindings,
        "scalarLayout": {
            "constants": [],
            "bindings": [
                {"binding": binding["name"], "layout": copy.deepcopy(layout)}
                for binding in bindings
            ],
        },
        "specializationConstants": copy.deepcopy(constants),
        "provenance": {"pipeline": "metal-to-crossgl", "target": target},
    }


def _inputs():
    return {
        "input_values": {
            "dtype": "float32",
            "shape": [4],
            "values": [1.0, 2.0, 3.0, 4.0],
        }
    }


def _outputs():
    return {
        "output_values": {
            "dtype": "float32",
            "shape": [4],
        }
    }


def _add_directx_dispatch_info_binding(descriptor):
    layout = {
        "physicalType": "uint3",
        "elementType": "uint32",
        "elementSizeBytes": 12,
        "elementStrideBytes": 12,
        "alignmentBytes": 16,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-constant-buffer",
        "runtimeSized": False,
        "vectorWidth": 3,
        "memberName": "crossglNumWorkGroups",
        "blockSizeBytes": 16,
    }
    provenance = {
        "kind": "generated-execution-input",
        "executionInput": {
            "kind": "dispatch-workgroup-count",
            "valueSource": "dispatch.workgroupCount",
            "coordinateSpace": "physical",
            "dimensions": 3,
            "memberName": "crossglNumWorkGroups",
        },
    }
    descriptor["bindings"].append(
        {
            "name": "CrossGLDispatchInfo",
            "kind": "constant-buffer",
            "type": "CrossGLDispatchInfo",
            "namespace": "cbv",
            "coordinates": {"set": 0, "binding": 4},
            "access": "read",
            "scalarLayout": copy.deepcopy(layout),
            "provenance": provenance,
        }
    )
    descriptor["scalarLayout"]["bindings"].append(
        {"binding": "CrossGLDispatchInfo", "layout": copy.deepcopy(layout)}
    )
    return descriptor


def _initialized_read_write_values():
    return {
        "dtype": "float32",
        "shape": [4],
        "values": [1.0, 2.0, 3.0, 4.0],
    }


def _build(tmp_path, target="directx", **overrides):
    descriptor = overrides.pop("descriptor", None) or _write_descriptor(
        tmp_path, target
    )
    return build_native_loader_dispatch_request(
        descriptor,
        tmp_path,
        overrides.pop("input_values", _inputs()),
        overrides.pop("output_values", _outputs()),
        overrides.pop("dispatch_geometry", (2, 1, 1)),
        overrides.pop("specialization_values", {}),
        expected_target=overrides.pop("expected_target", target),
        **overrides,
    )


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_native_loader_preserves_explicit_allocation_views(tmp_path, target):
    inputs = {
        name: RuntimeValue(
            name=name, **value, allocation=RuntimeAllocationView(name, 16, 16, 48)
        )
        for name, value in _inputs().items()
    }
    outputs = {
        name: RuntimeValue(
            name=name, **value, allocation=RuntimeAllocationView(name, 8, 16, 32)
        )
        for name, value in _outputs().items()
    }
    request = _build(tmp_path, target, input_values=inputs, output_values=outputs)
    expected = {**inputs, **outputs}
    for resource in request.execution_plan.resource_bindings:
        assert resource.allocation == expected[resource.binding.name].allocation


@pytest.mark.parametrize("target", ("directx", "opengl"))
@pytest.mark.parametrize("typed", (False, True))
@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("encoded", (False, True))
def test_native_loader_owns_caller_payloads(tmp_path, target, typed, nested, encoded):
    words = [0, 0x80000000, 0x7FC12345, 0x7F800000] if encoded else [1.0, 2.0, 3.0, 4.0]
    payload = [words[:2], words[2:]] if nested else words[:]
    original = copy.deepcopy(payload)
    specification = {
        "dtype": "float32",
        "shape": [2, 2] if nested else [4],
        "values": payload,
    }
    if encoded:
        specification["encoding"] = "ieee754-binary32"
    inputs = {
        "input_values": (
            RuntimeValue(name="input_values", **specification)
            if typed
            else specification
        )
    }
    outputs = {
        "output_values": (
            RuntimeValue(name="output_values", **specification)
            if typed
            else specification
        )
    }
    first = _build(tmp_path, target, input_values=inputs, output_values=outputs)
    if nested:
        payload[0][0] = 9
    else:
        payload[0] = 9
    for value in (*first.fixture.inputs, *first.fixture.expected_outputs):
        assert value.values == original
        assert value.values is not payload
    for resource in first.execution_plan.resource_bindings:
        assert resource.value.values == original
    directory = tmp_path / "second"
    directory.mkdir()
    second = _build(directory, target, input_values=inputs, output_values=outputs)
    assert second.fixture.inputs[0].values == payload
    assert first.fixture.inputs[0].values == original


def test_native_loader_validates_the_owned_payload(tmp_path, monkeypatch):
    from crosstl.project import native_loader_dispatch

    inputs = _inputs()
    original = copy.deepcopy(inputs["input_values"]["values"])
    validate = native_loader_dispatch._validate_buffer_values

    def observe(values, **kwargs):
        if kwargs["role"] == "input":
            inputs["input_values"]["values"][0] = "changed during validation"
        return validate(values, **kwargs)

    monkeypatch.setattr(native_loader_dispatch, "_validate_buffer_values", observe)
    request = _build(tmp_path, input_values=inputs)
    assert request.fixture.inputs[0].values == original
    assert request.execution_plan.resource_bindings[0].value.values == original


@pytest.mark.parametrize("allocation", ({}, 0, "buffer"))
def test_native_loader_rejects_invalid_allocation_objects(tmp_path, allocation):
    inputs = {
        name: RuntimeValue(name=name, **value, allocation=allocation)
        for name, value in _inputs().items()
    }
    with pytest.raises(NativeLoaderDispatchError, match="value-allocation-invalid"):
        _build(tmp_path, input_values=inputs)


@pytest.mark.parametrize(
    ("target", "entry_point", "namespaces", "artifact_format"),
    [
        ("directx", "CSMain", ["srv", "uav"], "HLSL source"),
        (
            "opengl",
            "main",
            ["storage-buffer", "storage-buffer"],
            "GLSL source",
        ),
    ],
)
def test_builds_preflighted_native_runtime_request(
    tmp_path, target, entry_point, namespaces, artifact_format
):
    request = _build(tmp_path, target)
    artifact_bytes = request.artifact_path.read_bytes()

    assert isinstance(request, RuntimeExecutionRequest)
    assert (
        request.artifact_path == (
            tmp_path
            / f"artifacts/{target}/copy.{'hlsl' if target == 'directx' else 'comp'}"
        ).resolve()
    )
    assert request.project_root == tmp_path.resolve()
    assert request.artifact["target"] == target
    assert request.artifact["artifactFormat"] == artifact_format
    assert request.artifact_identity is not None
    assert request.artifact_identity.size_bytes == len(artifact_bytes)
    assert (
        request.artifact_identity.hash_value == hashlib.sha256(
            artifact_bytes
        ).hexdigest()
    )
    assert request.artifact_identity.hash_algorithm == "sha256"
    assert request.artifact_identity.artifact_id == f"copy:{target}"
    assert request.fixture.entry_point == entry_point
    assert request.execution_plan is not None
    assert request.execution_plan.diagnostics == ()
    assert prepare_runtime_execution(request).diagnostics == ()
    assert request.execution_plan.dispatch == request.adapter_contract.dispatch
    assert request.execution_plan.dispatch.entry_point == entry_point
    assert request.execution_plan.dispatch.workgroup_size == (64, 1, 1)
    assert request.execution_plan.dispatch.workgroup_count == (2, 1, 1)
    assert request.execution_plan.dispatch.global_size == (128, 1, 1)

    bindings = request.adapter_contract.resource_bindings
    assert [binding.name for binding in bindings] == [
        "input_values",
        "output_values",
    ]
    assert [binding.metadata["bindingNamespace"] for binding in bindings] == namespaces
    assert [(binding.set, binding.binding) for binding in bindings] == [(0, 0), (0, 1)]
    assert [binding.access for binding in bindings] == ["read", "write"]
    assert [binding.type_name for binding in bindings] == ["float[]", "float[]"]
    assert bindings[0].metadata["scalarLayout"]["elementType"] == "float32"
    assert [bound.source for bound in request.execution_plan.resource_bindings] == [
        "input",
        "expectedOutput",
    ]


@pytest.mark.parametrize(
    ("target", "storage_layout", "alignment_bytes"),
    [
        ("directx", "hlsl-structured-buffer", 4),
        ("opengl", "std430", 8),
    ],
)
def test_builds_vector_resource_request(
    tmp_path, target, storage_layout, alignment_bytes
):
    descriptor = _write_descriptor(tmp_path, target)
    vector_layout = {
        "physicalType": "float2",
        "elementType": "float32",
        "elementSizeBytes": 8,
        "elementStrideBytes": 8,
        "alignmentBytes": alignment_bytes,
        "memberOffsetBytes": 0,
        "storageLayout": storage_layout,
        "runtimeSized": True,
        "vectorWidth": 2,
    }
    for index in range(2):
        descriptor["bindings"][index]["type"] = (
            ("StructuredBuffer<float2>" if index == 0 else "RWStructuredBuffer<float2>")
            if target == "directx"
            else "vec2[]"
        )
        descriptor["bindings"][index]["scalarLayout"] = copy.deepcopy(vector_layout)
        descriptor["scalarLayout"]["bindings"][index]["layout"] = copy.deepcopy(
            vector_layout
        )

    values = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
    request = _build(
        tmp_path,
        target,
        descriptor=descriptor,
        input_values={
            "input_values": {
                "dtype": "float32",
                "shape": [4, 2],
                "values": values,
            }
        },
        output_values={
            "output_values": {
                "dtype": "float32",
                "shape": [4, 2],
                "values": values,
            }
        },
    )

    bindings = request.adapter_contract.resource_bindings
    assert [binding.metadata["byteStride"] for binding in bindings] == [8, 8]
    assert [binding.metadata["scalarLayout"] for binding in bindings] == [
        vector_layout,
        vector_layout,
    ]
    allocations = {
        item.binding.name: item.allocation
        for item in request.execution_plan.resource_bindings
    }
    assert allocations["input_values"].byte_length == 32
    assert allocations["input_values"].allocation_byte_length == 32
    assert allocations["output_values"].byte_length == 32
    assert allocations["output_values"].allocation_byte_length == 32


@pytest.mark.parametrize("target", ["directx", "opengl"])
@pytest.mark.parametrize(
    ("dtype", "physical_type", "values"),
    [
        ("int64", "int64_t", [-(1 << 63), -1, 0, (1 << 63) - 1]),
        ("uint64", "uint64_t", [0, 1, 1 << 63, (1 << 64) - 1]),
    ],
)
def test_builds_64_bit_scalar_resource_request(
    tmp_path,
    target,
    dtype,
    physical_type,
    values,
):
    descriptor = _write_descriptor(tmp_path, target)
    scalar_layout = {
        "physicalType": physical_type,
        "elementType": dtype,
        "elementSizeBytes": 8,
        "elementStrideBytes": 8,
        "alignmentBytes": 8,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-structured-buffer" if target == "directx" else "std430",
        "runtimeSized": True,
    }
    for index, binding in enumerate(descriptor["bindings"]):
        binding["scalarLayout"] = copy.deepcopy(scalar_layout)
        descriptor["scalarLayout"]["bindings"][index]["layout"] = copy.deepcopy(
            scalar_layout
        )

    request = _build(
        tmp_path,
        target,
        descriptor=descriptor,
        input_values={
            "input_values": {
                "dtype": dtype,
                "shape": [4],
                "values": values,
            }
        },
        output_values={
            "output_values": {
                "dtype": dtype,
                "shape": [4],
                "values": values,
            }
        },
    )

    bindings = request.adapter_contract.resource_bindings
    assert [binding.metadata["byteStride"] for binding in bindings] == [8, 8]
    assert [binding.metadata["scalarLayout"] for binding in bindings] == [
        scalar_layout,
        scalar_layout,
    ]
    assert [
        item.allocation.byte_length for item in request.execution_plan.resource_bindings
    ] == [32, 32]


@pytest.mark.parametrize(
    ("dtype", "value"),
    [("int64", 1 << 63), ("uint64", -1), ("uint64", 1 << 64)],
)
def test_rejects_out_of_range_64_bit_runtime_values(tmp_path, dtype, value):
    inputs = {
        "input_values": {
            "dtype": dtype,
            "shape": [1],
            "values": [value],
        }
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, input_values=inputs)

    assert caught.value.code.endswith(".value-data-invalid")


def test_builds_directx_vector_constant_buffer_request(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    vector_layout = {
        "physicalType": "uint3",
        "elementType": "uint32",
        "elementSizeBytes": 12,
        "elementStrideBytes": 12,
        "alignmentBytes": 16,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-constant-buffer",
        "runtimeSized": False,
        "vectorWidth": 3,
        "memberName": "workgroupCount",
        "blockSizeBytes": 16,
    }
    descriptor["bindings"][0].update(
        {
            "kind": "constant-buffer",
            "type": "DispatchInfo",
            "namespace": "cbv",
            "scalarLayout": copy.deepcopy(vector_layout),
        }
    )
    descriptor["scalarLayout"]["bindings"][0]["layout"] = copy.deepcopy(vector_layout)

    request = _build(
        tmp_path,
        descriptor=descriptor,
        input_values={
            "input_values": {
                "dtype": "uint32",
                "shape": [3],
                "values": [2, 3, 4],
            }
        },
    )

    binding = request.adapter_contract.resource_bindings[0]
    assert binding.kind == "constant-buffer"
    assert binding.metadata["byteStride"] == 12
    assert binding.metadata["scalarLayout"] == vector_layout
    allocation = request.execution_plan.resource_bindings[0].allocation
    assert allocation.byte_length == 16
    assert allocation.allocation_byte_length == 16


def test_derives_directx_dispatch_info_from_workgroup_counts(tmp_path):
    descriptor = _add_directx_dispatch_info_binding(_write_descriptor(tmp_path))

    request = _build(
        tmp_path,
        descriptor=descriptor,
        dispatch_geometry=(2, 3, 4),
    )

    inputs = {value.name: value for value in request.fixture.inputs}
    dispatch_info = inputs["CrossGLDispatchInfo"]
    assert dispatch_info.dtype == "uint32"
    assert dispatch_info.shape == (3,)
    assert dispatch_info.values == [2, 3, 4]
    assert dispatch_info.metadata == {
        "source": "dispatch.workgroupCount",
        "executionInput": {
            "kind": "dispatch-workgroup-count",
            "valueSource": "dispatch.workgroupCount",
            "coordinateSpace": "physical",
            "dimensions": 3,
            "memberName": "crossglNumWorkGroups",
        },
    }
    bound = {
        item.binding.name: item for item in request.execution_plan.resource_bindings
    }
    assert bound["CrossGLDispatchInfo"].source == "input"
    assert bound["CrossGLDispatchInfo"].value == dispatch_info
    assert request.execution_plan.dispatch.workgroup_count == (2, 3, 4)
    assert request.execution_plan.dispatch.global_size == (128, 3, 4)


def test_accepts_matching_caller_dispatch_info_and_retains_derived_provenance(
    tmp_path,
):
    descriptor = _add_directx_dispatch_info_binding(_write_descriptor(tmp_path))
    input_values = {
        **_inputs(),
        "CrossGLDispatchInfo": {
            "dtype": "uint32",
            "shape": [3],
            "values": [2, 1, 1],
            "metadata": {"source": "caller"},
        },
    }

    request = _build(
        tmp_path,
        descriptor=descriptor,
        input_values=input_values,
        dispatch_geometry=(2, 1, 1),
    )

    inputs = {value.name: value for value in request.fixture.inputs}
    assert inputs["CrossGLDispatchInfo"].values == [2, 1, 1]
    assert inputs["CrossGLDispatchInfo"].metadata["source"] == (
        "dispatch.workgroupCount"
    )


def test_rejects_caller_dispatch_info_that_conflicts_with_geometry(tmp_path):
    descriptor = _add_directx_dispatch_info_binding(_write_descriptor(tmp_path))
    input_values = {
        **_inputs(),
        "CrossGLDispatchInfo": {
            "dtype": "uint32",
            "shape": [3],
            "values": [1, 1, 1],
        },
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            descriptor=descriptor,
            input_values=input_values,
            dispatch_geometry=(2, 1, 1),
        )

    assert caught.value.code.endswith(".execution-input-conflict")
    assert caught.value.path == "$.inputValues.CrossGLDispatchInfo"
    assert caught.value.details["derivedValues"] == [2, 1, 1]


def test_rejects_unknown_derived_execution_input_contract(tmp_path):
    descriptor = _add_directx_dispatch_info_binding(_write_descriptor(tmp_path))
    descriptor["bindings"][-1]["provenance"]["executionInput"][
        "kind"
    ] = "logical-grid-size"

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".execution-input-unsupported")
    assert caught.value.path == "$.bindings[2].provenance.executionInput"


def test_rejects_partial_directx_vector_resource_value(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    vector_layout = {
        "physicalType": "float2",
        "elementType": "float32",
        "elementSizeBytes": 8,
        "elementStrideBytes": 8,
        "alignmentBytes": 4,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-structured-buffer",
        "runtimeSized": True,
        "vectorWidth": 2,
    }
    descriptor["bindings"][0]["scalarLayout"] = copy.deepcopy(vector_layout)
    descriptor["scalarLayout"]["bindings"][0]["layout"] = copy.deepcopy(vector_layout)

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            descriptor=descriptor,
            input_values={
                "input_values": {
                    "dtype": "float32",
                    "shape": [3],
                    "values": [1.0, 2.0, 3.0],
                }
            },
        )

    assert caught.value.code.endswith(".resource-layout-mismatch")
    assert caught.value.details["vectorWidth"] == 2


@pytest.mark.parametrize(
    ("target", "artifact_format", "extension", "artifact_bytes"),
    [
        (
            "directx",
            "DXIL binary",
            "dxil",
            b"DXBC" + bytes(range(32)) + b"DXIL",
        ),
        (
            "opengl",
            "SPIR-V binary",
            "spv",
            b"\x03\x02\x23\x07\x00\x00\x01\x00\x00\x00\x00\x00",
        ),
    ],
)
def test_builds_preflighted_compiled_native_runtime_request(
    tmp_path, target, artifact_format, extension, artifact_bytes
):
    descriptor = _write_descriptor(
        tmp_path,
        target,
        artifact_format=artifact_format,
        artifact_bytes=artifact_bytes,
    )
    specialization_values = {3: 4} if target == "directx" else {3: 16}

    request = _build(
        tmp_path,
        target,
        descriptor=descriptor,
        specialization_values=specialization_values,
    )

    digest = hashlib.sha256(artifact_bytes).hexdigest()
    assert (
        request.artifact_path == (
            tmp_path / f"artifacts/{target}/copy.{extension}"
        ).resolve()
    )
    assert request.artifact["artifactFormat"] == artifact_format
    assert request.artifact["sizeBytes"] == len(artifact_bytes)
    assert request.artifact["hash"] == {
        "algorithm": "sha256",
        "value": digest,
    }
    assert request.artifact_identity is not None
    assert request.artifact_identity.size_bytes == len(artifact_bytes)
    assert request.artifact_identity.hash_value == digest
    assert request.artifact_identity.hash_algorithm == "sha256"
    assert request.artifact_identity.artifact_id == f"copy:{target}"
    assert request.fixture.selector.path == f"artifacts/{target}/copy.{extension}"
    assert request.execution_plan is not None
    assert request.execution_plan.diagnostics == ()

    constant = request.adapter_contract.specialization_constants[0]
    assert constant.constant_id == 3
    assert constant.value == specialization_values[3]
    if target == "directx":
        assert constant.kind == "compile-time-constant"
        assert constant.metadata["mechanism"] == "compiled"
    else:
        assert constant.kind == "specialization-constant"


@pytest.mark.parametrize(
    ("target", "artifact_format"),
    [
        ("directx", "DXIL"),
        ("directx", "SPIR-V binary"),
        ("opengl", "DXIL binary"),
        ("opengl", "SPIR-V assembly"),
    ],
)
def test_rejects_other_compiled_artifact_formats(tmp_path, target, artifact_format):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["artifact"]["format"] = artifact_format

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, target, descriptor=descriptor)

    assert caught.value.code.endswith(".artifact-format-unsupported")
    assert caught.value.details["actualFormat"] == artifact_format


def test_rejects_unmaterialized_directx_specialization_for_dxil(tmp_path):
    descriptor = _write_descriptor(
        tmp_path,
        "directx",
        artifact_format="DXIL binary",
        artifact_bytes=b"DXBC" + bytes(range(32)) + b"DXIL",
        constants=[
            {
                "id": 3,
                "name": "vector_width",
                "dtype": "uint32",
                "required": True,
                "default": 4,
            }
        ],
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".specialization-unmaterialized")


def test_rejects_non_numeric_opengl_specialization_id_for_spirv(tmp_path):
    descriptor = _write_descriptor(
        tmp_path,
        "opengl",
        artifact_format="SPIR-V binary",
        artifact_bytes=b"\x03\x02\x23\x07\x00\x00\x01\x00\x00\x00\x00\x00",
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            "opengl",
            descriptor=descriptor,
            specialization_values={"3": 4},
        )

    assert caught.value.code.endswith(".specialization-id-invalid")


def test_specialization_provenance_distinguishes_descriptor_default_and_explicit(
    tmp_path,
):
    descriptor = _write_descriptor(
        tmp_path,
        "opengl",
        constants=[
            {
                "id": 1,
                "name": "descriptor_value",
                "dtype": "uint32",
                "value": 2,
                "provenance": {"source": "reflection"},
            },
            {
                "id": 2,
                "name": "default_value",
                "dtype": "uint32",
                "default": 4,
                "provenance": {"source": "source-default"},
            },
            {
                "id": 3,
                "name": "explicit_value",
                "dtype": "uint32",
                "required": True,
                "default": 8,
                "provenance": {"source": "source-default"},
            },
        ],
    )

    request = _build(
        tmp_path,
        "opengl",
        descriptor=descriptor,
        specialization_values={3: 16},
    )

    constants = request.adapter_contract.specialization_constants
    assert [constant.constant_id for constant in constants] == [1, 2, 3]
    assert [constant.value_provenance["source"] for constant in constants] == [
        "descriptor",
        "default",
        "explicit",
    ]
    assert constants[0].value == 2
    assert constants[1].value is None
    assert constants[1].default == 4
    assert constants[2].value == 16
    assert constants[2].default == 8
    assert constants[2].overridden is True
    assert constants[2].value_provenance["descriptorProvenance"] == {
        "source": "source-default"
    }
    assert [bound.source for bound in request.execution_plan.constant_bindings] == [
        "value",
        "default",
        "value",
    ]


def test_wraps_native_loader_abi_validation_error(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    del descriptor["kind"]

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code == "project.native-loader-dispatch.descriptor-invalid"
    assert caught.value.path == "$"
    assert caught.value.details["abiDiagnostic"]["code"].startswith(
        "project.native-loader-abi."
    )
    assert caught.value.to_json() == {
        "severity": "error",
        "code": caught.value.code,
        "message": "Native loader ABI descriptor validation failed.",
        "path": "$",
        "details": caught.value.details,
    }


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        (lambda descriptor: descriptor.update(target="vulkan"), "target-unsupported"),
        (
            lambda descriptor: descriptor["artifact"].update(format="DXIL bytecode"),
            "artifact-format-unsupported",
        ),
        (
            lambda descriptor: (
                descriptor.update(stage="fragment"),
                descriptor["entryPoint"].update(stage="fragment"),
            ),
            "stage-unsupported",
        ),
    ],
)
def test_rejects_unsupported_target_stage_and_artifact_combinations(
    tmp_path, mutation, code
):
    descriptor = _write_descriptor(tmp_path)
    mutation(descriptor)

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor, expected_target=None)

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


def test_rejects_expected_target_mismatch(tmp_path):
    descriptor = _write_descriptor(tmp_path, "directx")

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor, expected_target="opengl")

    assert caught.value.code.endswith(".target-mismatch")
    assert caught.value.details == {
        "expectedTarget": "opengl",
        "actualTarget": "directx",
    }


@pytest.mark.parametrize(
    "package_path",
    [
        "/tmp/copy.hlsl",
        "../copy.hlsl",
        "C:/copy.hlsl",
        "artifacts//directx/copy.hlsl",
        "artifacts/./directx/copy.hlsl",
        "artifacts/directx/copy.hlsl/",
    ],
)
def test_rejects_unsafe_and_non_normalized_artifact_paths(tmp_path, package_path):
    descriptor = _write_descriptor(tmp_path)
    descriptor["artifact"]["packagePath"] = package_path

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".artifact-path-invalid")


def test_rejects_artifact_symlink_escape(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.hlsl"
    outside.write_bytes(b"outside\n")
    artifact = tmp_path / descriptor["artifact"]["packagePath"]
    artifact.unlink()
    try:
        artifact.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".artifact-path-escape")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("sizeBytes", 1, "artifact-size-mismatch"),
        ("hash", {"algorithm": "sha256", "value": "0" * 64}, "artifact-hash-mismatch"),
    ],
)
def test_attests_artifact_size_and_hash_before_building_request(
    tmp_path, field, value, code
):
    descriptor = _write_descriptor(tmp_path)
    descriptor["artifact"][field] = value

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


@pytest.mark.parametrize(
    ("mutation", "input_values", "code"),
    [
        (
            lambda binding: binding.update(kind="texture"),
            _inputs,
            "resource-unsupported",
        ),
        (
            lambda binding: binding.update(namespace="uav"),
            _inputs,
            "resource-namespace-unsupported",
        ),
        (
            lambda binding: binding["coordinates"].update(set=1),
            _inputs,
            "resource-set-unsupported",
        ),
        (
            lambda binding: binding.update(access=None),
            lambda: {},
            "resource-unsupported",
        ),
    ],
)
def test_rejects_unsupported_resource_contracts(tmp_path, mutation, input_values, code):
    descriptor = _write_descriptor(tmp_path)
    mutation(descriptor["bindings"][0])

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor, input_values=input_values())

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


@pytest.mark.parametrize(
    ("target", "namespace"),
    [("directx", "uav"), ("opengl", "storage-buffer")],
)
def test_accepts_read_write_bindings_as_output_only(tmp_path, target, namespace):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][1]["access"] = "read_write"

    request = _build(tmp_path, target, descriptor=descriptor)

    binding = request.adapter_contract.resource_bindings[1]
    assert binding.name == "output_values"
    assert binding.access == "read_write"
    assert binding.metadata["bindingNamespace"] == namespace
    assert request.execution_plan.resource_bindings[1].source == "expectedOutput"


@pytest.mark.parametrize(
    ("target", "namespace"),
    [("directx", "uav"), ("opengl", "storage-buffer")],
)
def test_accepts_initialized_read_write_bindings_once(tmp_path, target, namespace):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][1]["access"] = "read_write"
    inputs = {
        **_inputs(),
        "output_values": _initialized_read_write_values(),
    }

    request = _build(
        tmp_path,
        target,
        descriptor=descriptor,
        input_values=inputs,
    )

    bindings = [
        binding
        for binding in request.adapter_contract.resource_bindings
        if binding.name == "output_values"
    ]
    assert len(bindings) == 1
    assert bindings[0].access == "read_write"
    assert bindings[0].metadata["bindingNamespace"] == namespace
    assert (bindings[0].set, bindings[0].binding) == (0, 1)
    assert [value.name for value in request.fixture.inputs] == [
        "input_values",
        "output_values",
    ]
    assert [value.name for value in request.fixture.expected_outputs] == [
        "output_values"
    ]
    planned = [
        binding
        for binding in request.execution_plan.resource_bindings
        if binding.binding.name == "output_values"
    ]
    assert len(planned) == 1
    assert planned[0].source == "input"
    assert planned[0].initial_value is not None
    assert planned[0].initial_value.values == [1.0, 2.0, 3.0, 4.0]
    assert planned[0].expected_output is not None
    assert planned[0].expected_output.name == "output_values"


@pytest.mark.parametrize(
    ("target", "input_kind", "input_namespace"),
    [
        ("directx", "constantbuffer", "cbv"),
        ("opengl", "uniform", "uniform-buffer"),
    ],
)
def test_normalizes_supported_resource_kind_aliases(
    tmp_path, target, input_kind, input_namespace
):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][0].update(
        kind=input_kind,
        namespace=input_namespace,
    )
    constant_layout = {
        "physicalType": "float",
        "elementType": "float32",
        "elementSizeBytes": 4,
        "elementStrideBytes": 4,
        "alignmentBytes": 16,
        "memberOffsetBytes": 0,
        "storageLayout": "hlsl-constant-buffer" if target == "directx" else "std140",
        "runtimeSized": False,
        "blockSizeBytes": 16,
    }
    descriptor["bindings"][0]["scalarLayout"] = copy.deepcopy(constant_layout)
    descriptor["scalarLayout"]["bindings"][0]["layout"] = copy.deepcopy(constant_layout)
    descriptor["bindings"][1]["kind"] = "storage-buffer"

    request = _build(tmp_path, target, descriptor=descriptor)

    assert [binding.kind for binding in request.adapter_contract.resource_bindings] == [
        "constant-buffer",
        "buffer",
    ]


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_descriptor_binding_order_does_not_change_runtime_contract(tmp_path, target):
    descriptor = _write_descriptor(tmp_path, target)
    reordered = copy.deepcopy(descriptor)
    reordered["bindings"].reverse()
    reordered["scalarLayout"]["bindings"].reverse()

    first = _build(tmp_path, target, descriptor=descriptor)
    second = _build(tmp_path, target, descriptor=reordered)

    assert first.adapter_contract.to_json() == second.adapter_contract.to_json()
    assert first.fixture.to_json() == second.fixture.to_json()
    assert first.execution_plan.to_json() == second.execution_plan.to_json()


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_rejects_read_write_binding_supplied_only_as_input(tmp_path, target):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][1]["access"] = "read_write"
    inputs = {
        **_inputs(),
        "output_values": {
            "dtype": "float32",
            "shape": [4],
            "values": [0.0, 0.0, 0.0, 0.0],
        },
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            target,
            descriptor=descriptor,
            input_values=inputs,
            output_values={},
        )

    assert caught.value.code.endswith(".value-missing")
    assert caught.value.details == {
        "missingInputs": [],
        "missingOutputs": ["output_values"],
    }


def test_rejects_empty_resource_contract(tmp_path):
    descriptor = _write_descriptor(tmp_path, constants=[])
    descriptor["bindings"] = []
    descriptor["scalarLayout"]["bindings"] = []

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            descriptor=descriptor,
            input_values={},
            output_values={},
        )

    assert caught.value.code.endswith(".resource-unsupported")


def test_rejects_duplicate_runtime_value_names(tmp_path):
    duplicate = RuntimeValue(
        name="input_values",
        dtype="float32",
        shape=(4,),
        values=[1.0, 2.0, 3.0, 4.0],
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, input_values=[duplicate, duplicate])

    assert caught.value.code.endswith(".value-duplicate")


@pytest.mark.parametrize(
    ("input_values", "output_values", "code"),
    [
        (_inputs, lambda: {}, "value-missing"),
        (
            lambda: {
                **_inputs(),
                "unknown": {"dtype": "float32", "shape": [1], "values": [0.0]},
            },
            _outputs,
            "value-extra",
        ),
        (
            lambda: {},
            lambda: {
                **_outputs(),
                "input_values": {"dtype": "float32", "shape": [4]},
            },
            "read-only-output",
        ),
    ],
)
def test_rejects_missing_extra_and_read_only_output_values(
    tmp_path, input_values, output_values, code
):
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            input_values=input_values(),
            output_values=output_values(),
        )

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_rejects_input_output_name_overlap_for_non_read_write_binding(tmp_path, target):
    outputs = _outputs()
    outputs["input_values"] = {"dtype": "float32", "shape": [4]}

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, target, output_values=outputs)

    assert caught.value.code.endswith(".value-duplicate")
    assert caught.value.path == "$.outputValues"
    assert caught.value.details == {"bindings": ["input_values"]}


@pytest.mark.parametrize(
    ("target", "field", "value", "code", "input_value", "output_value"),
    [
        (
            "directx",
            "dtype",
            "int32",
            "read-write-dtype-mismatch",
            "float32",
            "int32",
        ),
        (
            "opengl",
            "shape",
            [2, 2],
            "read-write-shape-mismatch",
            [4],
            [2, 2],
        ),
    ],
)
def test_rejects_incompatible_initialized_read_write_value_contracts(
    tmp_path, target, field, value, code, input_value, output_value
):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][1]["access"] = "read_write"
    inputs = {
        **_inputs(),
        "output_values": _initialized_read_write_values(),
    }
    outputs = _outputs()
    outputs["output_values"][field] = value

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            target,
            descriptor=descriptor,
            input_values=inputs,
            output_values=outputs,
        )

    assert caught.value.code.endswith(f".{code}")
    assert caught.value.path == f"$.outputValues.output_values.{field}"
    assert caught.value.details == {
        "binding": "output_values",
        "inputValue": input_value,
        "outputValue": output_value,
    }


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_validates_initialized_read_write_values_against_scalar_layout(
    tmp_path, target
):
    descriptor = _write_descriptor(tmp_path, target)
    descriptor["bindings"][1]["access"] = "read_write"
    descriptor["bindings"][1]["scalarLayout"]["physicalType"] = "int"
    descriptor["scalarLayout"]["bindings"][1]["layout"]["physicalType"] = "int"
    inputs = {
        **_inputs(),
        "output_values": _initialized_read_write_values(),
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            target,
            descriptor=descriptor,
            input_values=inputs,
        )

    assert caught.value.code.endswith(".resource-layout-mismatch")
    assert caught.value.path == "$.bindings[1].scalarLayout"
    assert caught.value.details["binding"] == "output_values"


def test_rejects_runtime_value_dtype_mismatched_with_scalar_layout(tmp_path):
    inputs = _inputs()
    inputs["input_values"]["dtype"] = "int32"
    inputs["input_values"]["values"] = [1, 2, 3, 4]

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, input_values=inputs)

    assert caught.value.code.endswith(".resource-layout-mismatch")
    assert caught.value.path == "$.bindings[0].scalarLayout"


def test_rejects_runtime_ambiguous_padded_scalar_layout(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    descriptor["bindings"][0]["scalarLayout"]["elementStrideBytes"] = 8
    descriptor["scalarLayout"]["bindings"][0]["layout"]["elementStrideBytes"] = 8

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".resource-layout-unsupported")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("alignmentBytes", None, "resource-layout-invalid"),
        ("memberOffsetBytes", 4, "resource-layout-unsupported"),
        ("runtimeSized", False, "resource-layout-unsupported"),
        ("storageLayout", "std140", "resource-layout-mismatch"),
        ("physicalType", "int", "resource-layout-mismatch"),
    ],
)
def test_rejects_incomplete_or_incompatible_physical_layouts(
    tmp_path, field, value, code
):
    descriptor = _write_descriptor(tmp_path, "opengl")
    descriptor["bindings"][0]["scalarLayout"][field] = value
    descriptor["scalarLayout"]["bindings"][0]["layout"][field] = value

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, "opengl", descriptor=descriptor)

    assert caught.value.code.endswith(f".{code}")


def _raw_descriptor(tmp_path, target="directx"):
    descriptor = _write_descriptor(tmp_path, target)
    for binding, type_name in zip(
        descriptor["bindings"], ("ByteAddressBuffer", "RWByteAddressBuffer")
    ):
        binding["type"] = type_name
        binding["scalarLayout"] = None
    descriptor["scalarLayout"]["bindings"] = []
    return descriptor


def test_builds_raw_word_buffer_request_without_inventing_a_scalar_layout(tmp_path):
    descriptor = _raw_descriptor(tmp_path)
    inputs, outputs = _inputs(), _outputs()
    inputs["input_values"].update(dtype="uint32", values=[0, 1, 0x80000000, 0xFFFFFFFF])
    outputs["output_values"]["dtype"] = "uint32"
    request = _build(
        tmp_path, descriptor=descriptor, input_values=inputs, output_values=outputs
    )
    assert not request.execution_plan.diagnostics
    for resource in request.execution_plan.resource_bindings:
        assert resource.binding.metadata["byteStride"] == 0
        assert "scalarLayout" not in resource.binding.metadata


@pytest.mark.parametrize("dtype", ("float32", "int32", "uint16", "uint64"))
def test_raw_loader_requires_explicit_unsigned_words(tmp_path, dtype):
    inputs = _inputs()
    inputs["input_values"].update(dtype=dtype, values=[0, 1, 2, 3])
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=_raw_descriptor(tmp_path), input_values=inputs)
    assert caught.value.code.endswith(".resource-layout-mismatch")


def test_raw_loader_rejects_a_contradictory_scalar_layout(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    descriptor["bindings"][0]["type"] = "ByteAddressBuffer"
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)
    assert caught.value.code.endswith(".resource-layout-mismatch")


def test_raw_layout_exception_does_not_apply_to_other_targets(tmp_path):
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, "opengl", descriptor=_raw_descriptor(tmp_path, "opengl"))
    assert caught.value.code.endswith(".resource-layout-unsupported")


def test_missing_scalar_layout_remains_fail_closed(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    descriptor["bindings"][0]["scalarLayout"] = None
    descriptor["scalarLayout"]["bindings"] = descriptor["scalarLayout"]["bindings"][1:]

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code == (
        "project.native-loader-dispatch.resource-layout-unsupported"
    )
    assert caught.value.path == "$.bindings[0].scalarLayout"
    assert caught.value.details == {"binding": "input_values"}


@pytest.mark.parametrize(
    ("input_values", "output_values", "code"),
    [
        (
            lambda: {
                "input_values": {
                    "dtype": "float32",
                    "shape": [4],
                    "values": [1.0, 2.0],
                }
            },
            _outputs,
            "value-size-mismatch",
        ),
        (
            _inputs,
            lambda: {"output_values": {"dtype": "float32", "shape": [0]}},
            "value-shape-invalid",
        ),
    ],
)
def test_rejects_invalid_runtime_value_sizes_and_output_shapes(
    tmp_path, input_values, output_values, code
):
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            input_values=input_values(),
            output_values=output_values(),
        )

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


@pytest.mark.parametrize(
    ("value",),
    [
        ("not-a-number",),
        (float("inf"),),
        (float("1e40"),),
    ],
)
def test_rejects_runtime_values_incompatible_with_declared_dtype(tmp_path, value):
    inputs = {
        "input_values": {
            "dtype": "float32",
            "shape": [4],
            "values": [value, value, value, value],
        }
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, input_values=inputs)

    assert caught.value.code.endswith(".value-data-invalid")


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_accepts_json_safe_nonfinite_float32_runtime_inputs(tmp_path, target):
    special_values = ["nan", "+infinity", "-infinity", 1.25]
    inputs = {
        "input_values": {
            "dtype": "float32",
            "shape": [4],
            "values": special_values,
        }
    }

    request = _build(tmp_path, target, input_values=inputs)

    runtime_input = next(
        value for value in request.fixture.inputs if value.name == "input_values"
    )
    assert runtime_input.values == special_values

    outputs = {
        "output_values": {
            "dtype": "float32",
            "shape": [4],
            "values": special_values,
        }
    }
    output_request = _build(tmp_path / "output-parity", target, output_values=outputs)
    runtime_output = next(
        value
        for value in output_request.fixture.expected_outputs
        if value.name == "output_values"
    )
    assert runtime_output.values == special_values
    assert json.dumps(output_request.fixture.to_json(), allow_nan=False)

    comparisons = compare_runtime_outputs(
        output_request.fixture.expected_outputs,
        {
            "output_values": {
                "dtype": "float32",
                "shape": [4],
                "values": [float("nan"), float("inf"), float("-inf"), 1.25],
            }
        },
    )
    assert comparisons[0]["status"] == PASSED
    assert comparisons[0]["nonFinitePolicy"] == "signed-infinity-and-nan-class"
    assert json.dumps(comparisons, allow_nan=False)


@pytest.mark.parametrize(
    "value",
    [
        "NaN",
        "inf",
        "-inf",
        "+inf",
        "infinity",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_rejects_noncanonical_or_bare_nonfinite_float32_expected_outputs(
    tmp_path, value
):
    outputs = {
        "output_values": {
            "dtype": "float32",
            "shape": [4],
            "values": [value, 1.0, 2.0, 3.0],
        }
    }
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, output_values=outputs)
    assert caught.value.code.endswith(".value-data-invalid")


@pytest.mark.parametrize(
    ("dtype", "token"),
    [
        ("float16", "+infinity"),
        ("float16", "-infinity"),
        ("float16", "nan"),
        ("int32", "+infinity"),
    ],
)
def test_rejects_nonfinite_tokens_for_non_float32_expected_outputs(dtype, token):
    from crosstl.project.native_loader_dispatch import _validate_buffer_values

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _validate_buffer_values(
            [token], dtype=dtype, path="$.values", name="result", role="output"
        )
    assert caught.value.code.endswith(".value-data-invalid")


def test_rejects_unrepresentable_output_tolerance_with_structured_diagnostic(
    tmp_path,
):
    outputs = _outputs()
    outputs["output_values"]["tolerance"] = {"absolute": 10**10000}

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, output_values=outputs)

    assert caught.value.code.endswith(".value-tolerance-invalid")


def test_rejects_ambiguous_specialization_numeric_id(tmp_path):
    descriptor = _write_descriptor(tmp_path, "opengl")
    descriptor["specializationConstants"].append(
        {
            "id": 3,
            "name": "duplicate",
            "dtype": "uint32",
            "default": 4,
        }
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, "opengl", descriptor=descriptor)

    assert caught.value.code.endswith(".specialization-id-ambiguous")


def test_rejects_ambiguous_specialization_runtime_name(tmp_path):
    descriptor = _write_descriptor(
        tmp_path,
        "opengl",
        constants=[
            {"id": 3, "name": "shared", "dtype": "uint32", "default": 4},
            {"id": 4, "name": "shared", "dtype": "uint32", "default": 8},
        ],
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, "opengl", descriptor=descriptor)

    assert caught.value.code.endswith(".specialization-name-ambiguous")


@pytest.mark.parametrize(
    ("constants", "values", "code"),
    [
        (
            [{"id": 3, "name": "required", "dtype": "uint32", "required": True}],
            {},
            "specialization-value-missing",
        ),
        (
            [{"id": 3, "name": "known", "dtype": "uint32", "default": 4}],
            {9: 4},
            "specialization-value-extra",
        ),
        (
            [{"id": 3, "name": "known", "dtype": "uint32", "default": 4}],
            {"3": 4},
            "specialization-id-invalid",
        ),
    ],
)
def test_rejects_missing_extra_and_non_numeric_specialization_values(
    tmp_path, constants, values, code
):
    descriptor = _write_descriptor(tmp_path, "opengl", constants=constants)

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(
            tmp_path,
            "opengl",
            descriptor=descriptor,
            specialization_values=values,
        )

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


def test_rejects_directx_specialization_override_not_materialized_in_source(tmp_path):
    descriptor = _write_descriptor(tmp_path, "directx")

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor, specialization_values={3: 8})

    assert caught.value.code.endswith(".specialization-override-unsupported")


def test_rejects_unrepresentable_float_specialization_with_structured_diagnostic(
    tmp_path,
):
    descriptor = _write_descriptor(
        tmp_path,
        "opengl",
        constants=[
            {
                "id": 3,
                "name": "scale",
                "dtype": "float32",
                "value": 10**10000,
            }
        ],
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, "opengl", descriptor=descriptor)

    assert caught.value.code.endswith(".specialization-value-invalid")


def test_directx_source_takes_a_required_specialization_from_the_dispatch(tmp_path):
    constant = {
        "id": 3,
        "name": "vector_width",
        "dtype": "uint32",
        "required": True,
    }
    descriptor = _write_descriptor(tmp_path, "directx", constants=[constant])
    request = _build(tmp_path, descriptor=descriptor, specialization_values={3: 8})
    (binding,) = request.execution_plan.constant_bindings
    assert (binding.constant.constant_id, binding.value) == (3, 8)

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)
    assert caught.value.code.endswith(".specialization-value-missing")

    # A compiled artifact no longer reads the macro.
    root = tmp_path / "compiled"
    root.mkdir()
    compiled = _write_descriptor(
        root,
        "directx",
        artifact_format="DXIL binary",
        artifact_bytes=b"DXBC" + bytes(range(32)) + b"DXIL",
        constants=[constant],
    )
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(root, descriptor=compiled, specialization_values={3: 8})
    assert caught.value.code.endswith(".specialization-unmaterialized")


def test_rejects_directx_specialization_with_default_but_no_materialized_value(
    tmp_path,
):
    descriptor = _write_descriptor(
        tmp_path,
        "directx",
        constants=[
            {
                "id": 3,
                "name": "vector_width",
                "dtype": "uint32",
                "required": True,
                "default": 4,
            }
        ],
    )

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".specialization-unmaterialized")


@pytest.mark.parametrize(
    "field",
    ["workgroupSize", "workgroup_size", "numthreads", "localSize", "local_size"],
)
def test_accepts_reflected_vector_workgroup_size_spellings(tmp_path, field):
    descriptor = _write_descriptor(tmp_path, "directx")
    descriptor["entryPoint"]["executionConfig"] = {field: [32, 2, 1]}

    request = _build(tmp_path, descriptor=descriptor)

    assert request.execution_plan.dispatch.workgroup_size == (32, 2, 1)
    assert request.execution_plan.dispatch.global_size == (64, 2, 1)


def test_accepts_reflected_opengl_local_size_components(tmp_path):
    descriptor = _write_descriptor(tmp_path, "opengl")
    descriptor["entryPoint"]["executionConfig"] = {
        "local_size_x": 16,
        "local_size_y": 4,
        "local_size_z": 2,
    }

    request = _build(tmp_path, "opengl", descriptor=descriptor)

    assert request.execution_plan.dispatch.workgroup_size == (16, 4, 2)
    assert request.execution_plan.dispatch.global_size == (32, 4, 2)


def test_rejects_conflicting_reflected_workgroup_size_spellings(tmp_path):
    descriptor = _write_descriptor(tmp_path, "directx")
    descriptor["entryPoint"]["executionConfig"] = {
        "numthreads": [64, 1, 1],
        "local_size_x": 32,
        "local_size_y": 1,
        "local_size_z": 1,
    }

    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, descriptor=descriptor)

    assert caught.value.code.endswith(".workgroup-size-ambiguous")
    assert caught.value.path == "$.entryPoint.executionConfig"
    assert caught.value.details["firstField"] == "numthreads"
    assert caught.value.details["conflictingField"] == "local_size_x/y/z"


@pytest.mark.parametrize(
    ("dispatch", "code"),
    [
        ((), "dispatch-dimensions-invalid"),
        ((1, 0, 1), "dispatch-dimensions-invalid"),
        ((1, 1, 1, 1), "dispatch-dimensions-invalid"),
        (
            {"entryPoint": "Other", "workgroupCount": [1, 1, 1]},
            "entry-point-mismatch",
        ),
        (
            {"workgroupCount": [1, 1, 1], "workgroupSize": [32, 1, 1]},
            "workgroup-size-mismatch",
        ),
    ],
)
def test_rejects_invalid_dispatch_geometry(tmp_path, dispatch, code):
    with pytest.raises(NativeLoaderDispatchError) as caught:
        _build(tmp_path, dispatch_geometry=dispatch)

    assert caught.value.code == f"project.native-loader-dispatch.{code}"


def test_accepts_runtime_dispatch_geometry_and_uses_reflected_workgroup_size(
    tmp_path,
):
    request = _build(
        tmp_path,
        dispatch_geometry=RuntimeDispatchGeometry(
            entry_point="CSMain",
            workgroup_count=(3,),
        ),
    )

    dispatch = request.execution_plan.dispatch
    assert dispatch.workgroup_count == (3,)
    assert dispatch.workgroup_size == (64, 1, 1)
    assert dispatch.global_size == (192, 1, 1)
    assert dispatch.metadata["workgroupSizeSource"] == "reflection"


def test_rejects_nonportable_and_opengl_non_main_entry_points(tmp_path):
    descriptor = _write_descriptor(tmp_path)
    descriptor["entryPoint"]["name"] = "copy-kernel"

    with pytest.raises(NativeLoaderDispatchError) as invalid:
        _build(tmp_path, descriptor=descriptor)

    assert invalid.value.code.endswith(".entry-point-invalid")

    descriptor = _write_descriptor(tmp_path, "opengl")
    descriptor["entryPoint"]["name"] = "copy_kernel"
    with pytest.raises(NativeLoaderDispatchError) as unsupported:
        _build(tmp_path, "opengl", descriptor=descriptor)

    assert unsupported.value.code.endswith(".entry-point-unsupported")
