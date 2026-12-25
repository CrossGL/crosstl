"""Native execution of WGSL compute artifacts through the ``wgpu`` Python package (WebGPU on Vulkan, Metal or D3D12)."""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .native_runtime_drivers import (
    _binding_requires_readback,
    _buffer_readback,
    _buffer_readback_encoding,
    _dtype_size,
    _input_observation_readback,
    _int_field,
    _native_buffer_element_count,
    _native_buffer_payload,
    _normalize_dtype,
    _runtime_value_name,
    _validate_input_observation_binding,
    _workgroup_count,
)
from .runtime_verification import (
    NativeRuntimeBufferBinding,
    NativeRuntimeDispatchRequest,
    RuntimeAdapterDispatchError,
    RuntimeAdapterSetupError,
    RuntimeExecutionError,
    RuntimeExecutorAvailability,
    RuntimeExecutorUnavailable,
)

__all__ = ["WebGPUComputeRuntime"]

_TARGET = "wgsl"
_STORAGE_KINDS = frozenset({None, "buffer", "storage-buffer"})
_UNIFORM_KINDS = frozenset({"constant-buffer", "uniform"})
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_ATTRIBUTE = r"@(group|binding)\s*\(\s*(\d+)[iu]?\s*,?\s*\)"
_BUFFER = re.compile(
    rf"{_ATTRIBUTE}\s*{_ATTRIBUTE}\s*var\s*<\s*(storage|uniform)\s*(?:,\s*(\w+)\s*,?\s*)?>"
)
_ENABLE = re.compile(r"\benable\s+([\w\s,]+);")
# The device features that the ``enable`` directives of WGSL need, by the name of the extension.
_FEATURES = {
    "f16": "shader-f16",
    "subgroups": "subgroups",
    "dual_source_blending": "dual-source-blending",
}
# The limits that a compute kernel may exceed on a device with the default ones.
_LIMITS = (
    "max-bind-groups",
    "max-bindings-per-bind-group",
    "max-storage-buffers-per-shader-stage",
    "max-storage-buffer-binding-size",
    "max-uniform-buffers-per-shader-stage",
    "max-buffer-size",
    "max-compute-workgroup-storage-size",
    "max-compute-invocations-per-workgroup",
    "max-compute-workgroup-size-x",
    "max-compute-workgroup-size-y",
    "max-compute-workgroup-size-z",
    "max-compute-workgroups-per-dimension",
)


def _setup_error(message, reason, **details):
    return RuntimeAdapterSetupError(
        message, details={"target": _TARGET, "reasonKind": reason, **details}
    )


def _aligned(size: int, alignment: int) -> int:
    return -(-size // alignment) * alignment


@dataclass
class _Allocation:
    """The bytes of one GPU buffer, and which of them were uploaded."""

    size: int
    data: bytearray
    written: bytearray
    buffer: Any = None

    def upload(self, offset: int, payload: bytes, name: str, allocation_id: str):
        end = offset + len(payload)
        for index, value in enumerate(payload, start=offset):
            if self.written[index] and self.data[index] != value:
                raise _setup_error(
                    "WebGPU shared allocation has conflicting upload values.",
                    "allocation-upload-conflict",
                    allocationId=allocation_id,
                    resource=name,
                )
        self.data[offset:end] = payload
        self.written[offset:end] = b"\x01" * len(payload)


@dataclass(frozen=True)
class _Binding:
    """One buffer binding of a dispatch, and what is read back from it."""

    name: str
    group: int
    binding: int
    layout: str
    allocation: str
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]
    encoding: str | None
    output: str | None
    observed: bool


@dataclass
class _Prepared:
    bindings: list[_Binding] = field(default_factory=list)
    allocations: dict[str, _Allocation] = field(default_factory=dict)


def _declared_buffers(source: str) -> dict[tuple[int, int], str]:
    """The binding layout type of each buffer that the WGSL ``source`` declares, by group and binding."""
    declared = {}
    for found in _BUFFER.finditer(_COMMENT.sub(" ", source)):
        first, first_index, second, second_index, space, access = found.groups()
        if first == second:
            continue
        indices = {first: int(first_index), second: int(second_index)}
        layout = "uniform"
        if space == "storage":
            layout = "storage" if access == "read_write" else "read-only-storage"
        declared[indices["group"], indices["binding"]] = layout
    return declared


def _required_features(source: str) -> set[str]:
    extensions = {
        name.strip()
        for directive in _ENABLE.findall(_COMMENT.sub(" ", source))
        for name in directive.split(",")
    }
    return {_FEATURES[name] for name in extensions if name in _FEATURES}


def _allocation_view(
    binding: NativeRuntimeBufferBinding, size: int, alignment: int
) -> tuple[str, int, int]:
    """The allocation, the offset in it and the byte size of the allocation of ``binding``."""
    view = binding.allocation
    if view is None:
        return f"binding:{binding.name}", 0, size
    offset, length = view.byte_offset, view.byte_length
    total = view.allocation_byte_length
    if length is None:
        length = size
    if total is None:
        total = offset + length
    details = {
        "resource": binding.name,
        "allocationId": view.allocation_id,
        "byteOffset": offset,
        "byteLength": length,
        "allocationByteLength": total,
    }
    if any(type(value) is not int or value < 0 for value in (offset, length, total)):
        raise _setup_error(
            "WebGPU allocation ranges must be whole byte counts.",
            "allocation-range-invalid",
            **details,
        )
    if length < size or offset + length > total:
        raise _setup_error(
            "WebGPU allocation view does not hold its buffer.",
            "allocation-view-out-of-bounds",
            **details,
        )
    if offset % alignment:
        raise _setup_error(
            "WebGPU allocation view is not aligned to the device's binding offset.",
            "allocation-view-misaligned",
            alignmentBytes=alignment,
            **details,
        )
    return f"allocation:{view.allocation_id}", offset, total


class WebGPUComputeRuntime:
    """Execute WGSL compute entry points on the default WebGPU adapter.

    The ``wgpu`` package is optional and imported on first use. A runtime without it, or without an adapter, reports
    itself unavailable. The device validates the shader, the bindings and the dispatch as a browser does.
    """

    name = "webgpu-compute-runtime"
    supports_input_observations = True

    def __init__(self, *, module_loader=None, force_fallback_adapter=False):
        self._module_loader = module_loader or importlib.import_module
        self.force_fallback_adapter = bool(force_fallback_adapter)
        self._adapter = None

    def is_available(self, adapter, request) -> RuntimeExecutorAvailability:
        _ = adapter, request
        try:
            device = self._gpu_adapter()
        except RuntimeExecutorUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={
                    "target": _TARGET,
                    "runtime": self.name,
                    "reasonKind": getattr(exc, "reason_kind", "device-unavailable"),
                },
            )
        return RuntimeExecutorAvailability(
            True,
            details={
                "target": _TARGET,
                "runtime": self.name,
                "reasonKind": "available",
                **self._device_details(device),
            },
        )

    def load_artifact(self, adapter, state, module_path) -> str:
        _ = adapter, state
        try:
            return Path(module_path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise _setup_error(
                f"WebGPU runtime artifact could not be read: {exc}",
                "artifact-unreadable",
                modulePath=str(module_path),
            ) from exc

    def dispatch(self, adapter, state, request: NativeRuntimeDispatchRequest):
        source = request.loaded_artifact
        if not isinstance(source, str):
            source = self.load_artifact(adapter, state, request.module_path)
        if not request.entry_point:
            raise _setup_error(
                "WebGPU dispatch requires an entry point.", "entry-point-invalid"
            )
        workgroups = _workgroup_count(request, target="WebGPU")
        constants = _pipeline_constants(request)
        gpu_adapter = self._gpu_adapter()
        device = self._device(gpu_adapter, _required_features(source))
        try:
            prepared = _prepare(request.buffers, _declared_buffers(source), device)
            payloads = self._execute(
                device, source, request.entry_point, constants, prepared, workgroups
            )
        except RuntimeExecutionError:
            raise
        except RuntimeExecutorUnavailable:
            raise
        except Exception as exc:
            raise RuntimeAdapterDispatchError(
                f"WebGPU dispatch failed: {exc}",
                details={
                    "target": _TARGET,
                    "runtime": self.name,
                    "reasonKind": "dispatch-failed",
                    "errorType": type(exc).__name__,
                    "entryPoint": request.entry_point,
                },
            ) from exc
        finally:
            device.destroy()
        if state is not None:
            state.details["webgpuRuntime"] = {
                **self._device_details(gpu_adapter),
                "shaderSHA256": hashlib.sha256(source.encode()).hexdigest(),
                "workgroupCount": list(workgroups),
                "bufferCount": len(prepared.bindings),
            }
        return {
            binding.output: _output(binding, payload)
            for binding, payload in payloads.items()
        }

    def _wgpu(self):
        try:
            return self._module_loader("wgpu")
        except Exception as exc:
            error = RuntimeExecutorUnavailable(
                "The Python WebGPU bindings are unavailable; install the optional 'wgpu' package to run WGSL "
                "runtime fixtures."
            )
            error.reason_kind = "dependency-unavailable"
            raise error from exc

    def _gpu_adapter(self):
        if self._adapter is None:
            gpu = self._wgpu().gpu
            try:
                found = gpu.request_adapter_sync(
                    power_preference="high-performance",
                    force_fallback_adapter=self.force_fallback_adapter,
                )
            except Exception as exc:
                raise RuntimeExecutorUnavailable(
                    f"No WebGPU adapter is available: {exc}"
                ) from exc
            if found is None:
                raise RuntimeExecutorUnavailable("No WebGPU adapter is available.")
            self._adapter = found
        return self._adapter

    @staticmethod
    def _device_details(adapter) -> dict[str, Any]:
        info = getattr(adapter, "info", None)
        info = info if isinstance(info, Mapping) else {}
        return {
            "device": info.get("device") or info.get("description"),
            "backend": info.get("backend_type"),
        }

    def _device(self, adapter, features: set[str]):
        missing = sorted(features - set(adapter.features))
        if missing:
            raise RuntimeExecutorUnavailable(
                f"The WebGPU adapter does not support {', '.join(missing)}."
            )
        limits = {
            name: adapter.limits[name] for name in _LIMITS if name in adapter.limits
        }
        try:
            return adapter.request_device_sync(
                required_features=sorted(features), required_limits=limits
            )
        except Exception as exc:
            raise _setup_error(
                f"WebGPU device creation failed: {exc}", "device-creation-failed"
            ) from exc

    def _execute(self, device, source, entry_point, constants, prepared, workgroups):
        usage = self._wgpu().BufferUsage
        for allocation in prepared.allocations.values():
            uniform = any(
                item.layout == "uniform"
                for item in prepared.bindings
                if prepared.allocations[item.allocation] is allocation
            )
            allocation.buffer = device.create_buffer_with_data(
                data=bytes(allocation.data),
                usage=usage.COPY_SRC
                | usage.STORAGE
                | (usage.UNIFORM if uniform else 0),
            )
        groups: dict[int, list[_Binding]] = {
            index: []
            for index in range(
                max((b.group for b in prepared.bindings), default=-1) + 1
            )
        }
        for binding in prepared.bindings:
            groups[binding.group].append(binding)
        layouts = [
            device.create_bind_group_layout(
                entries=[
                    {
                        "binding": item.binding,
                        "visibility": self._wgpu().ShaderStage.COMPUTE,
                        "buffer": {"type": item.layout},
                    }
                    for item in members
                ]
            )
            for members in groups.values()
        ]
        pipeline = device.create_compute_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=layouts),
            compute={
                "module": device.create_shader_module(code=source),
                "entry_point": entry_point,
                "constants": constants,
            },
        )
        encoder = device.create_command_encoder()
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(pipeline)
        for (index, members), layout in zip(groups.items(), layouts):
            entries = [
                {
                    "binding": item.binding,
                    "resource": {
                        "buffer": prepared.allocations[item.allocation].buffer,
                        "offset": item.offset,
                        "size": _bound_size(item),
                    },
                }
                for item in members
            ]
            compute_pass.set_bind_group(
                index, device.create_bind_group(layout=layout, entries=entries)
            )
        compute_pass.dispatch_workgroups(*workgroups)
        compute_pass.end()
        device.queue.submit([encoder.finish()])
        return {
            item: bytes(
                device.queue.read_buffer(
                    prepared.allocations[item.allocation].buffer,
                    item.offset,
                    _aligned(item.size, 4),
                )
            )[: item.size]
            for item in prepared.bindings
            if item.output is not None
        }


def _bound_size(binding: _Binding) -> int:
    return _aligned(binding.size, 16 if binding.layout == "uniform" else 4)


def _output(binding: _Binding, payload: bytes):
    if binding.observed:
        return _input_observation_readback(payload, binding.size, binding.size)
    return _buffer_readback(
        payload,
        binding.dtype,
        binding.shape,
        target="WebGPU",
        encoding=binding.encoding,
    )


def _pipeline_constants(request: NativeRuntimeDispatchRequest) -> dict[str, float]:
    """The values of the ``override`` declarations, by ``@id`` or by name."""
    constants = {}
    for name, binding in request.constants.items():
        value = binding.value
        if type(value) not in (bool, int, float) or (
            type(value) is float and not math.isfinite(value)
        ):
            raise _setup_error(
                "WebGPU pipeline constants are finite numbers or booleans.",
                "pipeline-constant-invalid",
                constant=name,
            )
        identifier = binding.constant.constant_id
        key = name if identifier is None else str(identifier)
        if key in constants:
            raise _setup_error(
                "WebGPU pipeline constants need distinct ids.",
                "pipeline-constant-invalid",
                constant=name,
            )
        constants[key] = float(value)
    return constants


def _prepare(buffers, declared, device) -> _Prepared:
    prepared = _Prepared()
    seen, outputs = set(), set()
    for name, binding in buffers.items():
        _validate_input_observation_binding(binding)
        resource = binding.binding
        if resource.kind not in _STORAGE_KINDS | _UNIFORM_KINDS:
            raise RuntimeExecutorUnavailable(
                f"WebGPU compute runtime supports buffer resources only: {name}."
            )
        if resource.binding is None:
            raise RuntimeExecutorUnavailable(
                f"WebGPU compute runtime requires an explicit binding for {name}."
            )
        place = _int_field(resource.set, default=0), _int_field(resource.binding)
        details = {"resource": name, "group": place[0], "binding": place[1]}
        if place in seen:
            raise _setup_error(
                "WebGPU buffers need distinct group and binding pairs.",
                "buffer-binding-invalid",
                **details,
            )
        seen.add(place)
        layout = declared.get(place)
        if layout is None:
            raise _setup_error(
                "The WGSL artifact declares no buffer at this group and binding.",
                "buffer-binding-undeclared",
                **details,
            )
        readback = _binding_requires_readback(binding)
        if readback and layout != "storage":
            raise _setup_error(
                "WebGPU outputs need a read_write storage buffer.",
                "resource-access-mismatch",
                **details,
            )
        dtype = _normalize_dtype(binding.dtype, target="WebGPU")
        encoding = _buffer_readback_encoding(binding, dtype)
        count = _native_buffer_element_count(binding)
        size = count * _dtype_size(dtype)
        if not size:
            raise _setup_error(
                "WebGPU buffers hold at least one element.", "buffer-empty", **details
            )
        limit = f"min-{'uniform' if layout == 'uniform' else 'storage'}-buffer-offset-alignment"
        allocation_id, offset, total = _allocation_view(
            binding, size, device.limits.get(limit, 256)
        )
        output = _runtime_value_name(binding) or name
        if readback or binding.observe_input:
            if output in outputs:
                raise _setup_error(
                    "WebGPU readback names must be unique.",
                    "output-name-ambiguous",
                    **details,
                )
            outputs.add(output)
        item = _Binding(
            name=name,
            group=place[0],
            binding=place[1],
            layout=layout,
            allocation=allocation_id,
            offset=offset,
            size=size,
            dtype=dtype,
            shape=tuple(int(value) for value in binding.shape),
            encoding=encoding,
            output=output if readback or binding.observe_input else None,
            observed=binding.observe_input,
        )
        prepared.bindings.append(item)
        total = max(total, offset + _bound_size(item))
        allocation = prepared.allocations.get(allocation_id)
        if allocation is None:
            total = _aligned(total, 16)
            allocation = _Allocation(total, bytearray(total), bytearray(total))
            prepared.allocations[allocation_id] = allocation
        elif total > allocation.size:
            raise _setup_error(
                "WebGPU allocation views disagree on the size of their allocation.",
                "allocation-size-conflict",
                **details,
            )
        if binding.value is not None:
            payload = _native_buffer_payload(
                binding, dtype, expected_count=count, target="WebGPU"
            )
            allocation.upload(offset, payload, name, allocation_id)
    return prepared
