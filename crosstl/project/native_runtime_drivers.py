"""Optional native runtime drivers for project runtime verification."""

from __future__ import annotations

import ctypes
import importlib
import math
import re
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from crosstl.translator.resource_storage import encoded_storage_dtype

from . import vulkan_versions
from .runtime_value_encoding import validate_value_encoding
from .runtime_values import flatten_scalars, flatten_values, pack_scalars
from .runtime_verification import (
    NativeRuntimeBufferBinding,
    NativeRuntimeDispatchRequest,
    RuntimeAdapterDispatchError,
    RuntimeAdapterSetupError,
    RuntimeExecutionRequest,
    RuntimeExecutorAvailability,
    RuntimeExecutorUnavailable,
    _NativeRuntimeUploadSnapshot,
)
from .storage_record_layout import validate_storage_record_layout
from .uniform_layout import (
    UNIFORM_BLOCK_STORAGE_LAYOUTS,
    validate_uniform_block_layout,
)


@dataclass(frozen=True)
class _PreparedDirectXBuffer:
    name: str
    namespace: str
    binding_index: int
    dtype: str
    shape: tuple[int, ...]
    source: str | None
    readback: bool
    output_name: str | None
    payload: bytes
    allocation_size: int
    stride: int = 0
    allocation_id: str | None = None
    byte_offset: int = 0
    byte_length: int | None = None
    upload: bool = True
    writable: bool = False
    allocation_explicit: bool = False
    readback_encoding: str | None = None
    raw: bool = False
    observe_input: bool = False

    @property
    def size(self) -> int:
        return self.byte_length if self.byte_length is not None else len(self.payload)


@dataclass
class _DirectXBufferResource:
    prepared: _PreparedDirectXBuffer
    upload_buffer: Any | None
    device_buffer: Any


@dataclass(frozen=True)
class _PreparedDirectXDispatch:
    request: NativeRuntimeDispatchRequest
    shader: bytes
    buffers: tuple[_PreparedDirectXBuffer, ...]
    workgroup_count: tuple[int, int, int]


@dataclass(frozen=True)
class _DirectXConstantValue:
    name: str
    binding_index: int
    byte_offset: int
    dtype: str
    payload: bytes


@dataclass(frozen=True)
class _PreparedVulkanBuffer:
    name: str
    set_index: int
    binding_index: int
    resource_kind: str | None
    dtype: str
    shape: tuple[int, ...]
    source: str | None
    readback: bool
    output_name: str | None
    payload: bytes
    readback_encoding: str | None = None

    @property
    def size(self) -> int:
        return len(self.payload)


@dataclass
class _VulkanBufferResource:
    prepared: _PreparedVulkanBuffer
    buffer: Any
    memory: Any


@dataclass(frozen=True)
class _PreparedOpenGLBuffer:
    name: str
    binding_index: int
    resource_kind: str | None
    dtype: str
    shape: tuple[int, ...]
    source: str | None
    readback: bool
    output_name: str | None
    payload: bytes
    allocation_size: int
    allocation_id: str | None = None
    byte_offset: int = 0
    byte_length: int | None = None
    upload: bool = True
    writable: bool = False
    allocation_explicit: bool = False
    readback_encoding: str | None = None
    observe_input: bool = False

    @property
    def size(self) -> int:
        return self.byte_length if self.byte_length is not None else len(self.payload)


@dataclass(frozen=True)
class _PreparedOpenGLSpecialization:
    name: str
    constant_id: int
    dtype: str
    value: Any
    encoded_word: int
    source: str | None
    value_provenance: Mapping[str, Any]

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "id": self.constant_id,
            "dtype": self.dtype,
            "value": self.value,
            "valueProvenance": dict(self.value_provenance),
        }
        if self.source is not None:
            payload["source"] = self.source
        return payload


@dataclass(frozen=True)
class _PreparedOpenGLDispatch:
    request: NativeRuntimeDispatchRequest
    shader_artifact: str | bytes
    buffers: tuple[_PreparedOpenGLBuffer, ...]
    specialization_bindings: Mapping[str, Any]
    uniform_bindings: Mapping[str, Any]
    specializations: tuple[_PreparedOpenGLSpecialization, ...]
    workgroup_count: tuple[int, int, int]


@dataclass(frozen=True)
class _PreparedSequenceAllocation:
    key: tuple[Any, ...]
    allocation_id: str
    views: tuple[Any, ...]
    upload_payload: bytes | None


@dataclass(frozen=True)
class _OpenGLSPIRVAPI:
    gl: Any
    specialize_shader: Any
    specialize_entry_point: str
    binary_format: int


class _OpenGLSPIRVUnavailable(RuntimeError):
    def __init__(self, message: str, *, details: Mapping[str, Any]):
        super().__init__(message)
        self.details = dict(details)


_BOOL_TYPES = frozenset({bool})
_INT_TYPES = frozenset({int})
_OPENGL_SPIRV_HEADER_BYTE_LENGTH = 5 * 4
_OPENGL_SUBGROUP_SIZE_KHR = 0x9532
_OPENGL_SUBGROUP_EXTENSION = "GL_KHR_shader_subgroup"
_OPENGL_VERSION = 0x1F02
_OPENGL_REQUIRED_SUBGROUP_WIDTH_RE = re.compile(
    r"^\s*#define\s+CROSSTL_REQUIRED_SUBGROUP_WIDTH\s+" r"(?P<width>[^\s]+)\s*$",
    re.MULTILINE,
)
_DIRECTX_MAX_PADDED_DESCRIPTOR_COUNT = 4096


class _OpenGLSPIRVComputeShader:
    def __init__(self, api: _OpenGLSPIRVAPI, *, shader: int, program: int):
        self.api = api
        self.shader = shader
        self.program = program
        self.released = False

    def set_uniform(self, name: str, binding: Any) -> None:
        gl = self.api.gl
        try:
            location = int(gl.glGetUniformLocation(self.program, name))
        except Exception as exc:
            raise _opengl_setup_error(
                f"OpenGL runtime uniform {name!r} could not be queried: {exc}",
                "uniform-query-failed",
                constant=name,
            ) from exc
        if location < 0:
            raise _opengl_setup_error(
                f"OpenGL runtime constant {name!r} is not an active uniform.",
                "active-uniform-missing",
                constant=name,
            )

        values, suffix = _prepare_opengl_uniform_values(name, binding)
        function_name = f"glUniform{len(values)}{suffix}"
        function = getattr(gl, function_name, None)
        if not _opengl_entry_point_available(function):
            raise _opengl_setup_error(
                f"OpenGL runtime uniform entry point {function_name} is unavailable.",
                "uniform-entry-point-unavailable",
                constant=name,
                missingEntryPoints=[function_name],
            )
        try:
            gl.glUseProgram(self.program)
            function(location, *values)
        except RuntimeAdapterSetupError:
            raise
        except Exception as exc:
            raise _opengl_setup_error(
                f"OpenGL runtime constant {name!r} could not be bound: {exc}",
                "constant-binding-failed",
                constant=name,
            ) from exc
        finally:
            try:
                gl.glUseProgram(0)
            except Exception:
                pass

    def run(self, *, group_x: int, group_y: int, group_z: int) -> None:
        gl = self.api.gl
        gl.glUseProgram(self.program)
        try:
            gl.glDispatchCompute(group_x, group_y, group_z)
        finally:
            gl.glUseProgram(0)

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        gl = self.api.gl
        try:
            gl.glDeleteProgram(self.program)
        finally:
            gl.glDeleteShader(self.shader)


class DirectXComputeRuntime:
    """Optional Direct3D 12 compute runtime for buffer fixtures.

    ``compushady`` is imported lazily and receives the DXIL emitted by the
    native DirectX parity adapter. Its descriptor-list API represents
    contiguous CBV, SRV, and UAV registers in space zero. Sparse reflected
    layouts are padded with internal zeroed descriptors before resource
    creation; duplicate bindings and nonzero register spaces are rejected.
    """

    name = "directx-compute-runtime"
    supports_input_observations = True
    supported_platforms = ("win32",)

    def __init__(
        self,
        *,
        module_loader: Any | None = None,
        platform_name: str | None = None,
        buffer_view_executor: Any | None = None,
        worker_timeout_seconds: float = 120,
    ):
        self._module_loader = module_loader or importlib.import_module
        self.platform_name = platform_name or sys.platform
        self._buffer_view_executor = buffer_view_executor
        self.worker_timeout_seconds = worker_timeout_seconds

    def is_available(
        self,
        adapter: Any,
        request: RuntimeExecutionRequest,
    ) -> RuntimeExecutorAvailability:
        _ = adapter, request
        if not self._platform_supported():
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "Direct3D 12 compute runtime is available on Windows only; "
                    f"current platform is {self.platform_name}."
                ),
                details={
                    "reasonKind": "platform-unavailable",
                    "target": "directx",
                    "platform": self.platform_name,
                    "requiredPlatforms": list(self.supported_platforms),
                },
            )
        try:
            compushady = self._load_compushady()
        except RuntimeExecutorUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={
                    "reasonKind": "dependency-unavailable",
                    "target": "directx",
                    "missingPythonModules": ["compushady"],
                },
            )

        try:
            backend = compushady.get_backend()
        except Exception as exc:  # pragma: no cover - depends on local D3D loader
            return RuntimeExecutorAvailability(
                False,
                reason=f"Direct3D 12 backend initialization failed: {exc}",
                details={
                    "reasonKind": "direct3d-runtime-unavailable",
                    "target": "directx",
                    "error": str(exc),
                },
            )
        backend_name = _compushady_backend_name(backend)
        if backend_name != "d3d12":
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "compushady is not using its Direct3D 12 backend; "
                    f"active backend is {backend_name or 'unknown'}."
                ),
                details={
                    "reasonKind": "backend-unavailable",
                    "target": "directx",
                    "requiredBackend": "d3d12",
                    "activeBackend": backend_name,
                },
            )
        try:
            device = self._select_device(compushady)
        except Exception as exc:  # pragma: no cover - depends on local adapters
            return RuntimeExecutorAvailability(
                False,
                reason=f"Direct3D 12 device selection failed: {exc}",
                details={
                    "reasonKind": "device-selection-failed",
                    "target": "directx",
                    "runtime": self.name,
                    "error": str(exc),
                },
            )
        if device is None:
            return RuntimeExecutorAvailability(
                False,
                reason="No Direct3D 12 compute device is available.",
                details={
                    "reasonKind": "device-unavailable",
                    "target": "directx",
                    "runtime": self.name,
                },
            )

        details: dict[str, Any] = {
            "reasonKind": "available",
            "target": "directx",
            "runtime": self.name,
            "backend": backend_name,
        }
        device_name = getattr(device, "name", None)
        if isinstance(device_name, str) and device_name:
            details["device"] = device_name
        for field_name, detail_name in (
            ("is_hardware", "isHardware"),
            ("is_discrete", "isDiscrete"),
        ):
            value = getattr(device, field_name, None)
            if isinstance(value, bool):
                details[detail_name] = value
        return RuntimeExecutorAvailability(True, details=details)

    def load_artifact(self, adapter: Any, state: Any, module_path: Path) -> bytes:
        _ = adapter, state
        try:
            shader = Path(module_path).read_bytes()
        except OSError as exc:
            raise RuntimeAdapterSetupError(
                f"DirectX runtime artifact could not be read: {exc}",
                details={
                    "target": "directx",
                    "reasonKind": "artifact-read-failed",
                    "modulePath": str(module_path),
                },
            ) from exc
        if not shader:
            raise RuntimeAdapterSetupError(
                "DirectX runtime artifact is empty.",
                details={
                    "target": "directx",
                    "reasonKind": "artifact-empty",
                    "modulePath": str(module_path),
                },
            )
        return shader

    def dispatch(
        self,
        adapter: Any,
        state: Any,
        request: NativeRuntimeDispatchRequest,
    ) -> dict[str, Mapping[str, Any]]:
        return self.dispatch_sequence(adapter, state, (request,))

    def dispatch_sequence(
        self,
        adapter: Any,
        state: Any,
        requests: Sequence[NativeRuntimeDispatchRequest],
    ) -> dict[str, Mapping[str, Any]]:
        """Execute ordered dispatches with allocation IDs scoped to the sequence."""

        _ = adapter, state
        sequence = _validate_dispatch_sequence_requests(requests, target="directx")
        if not self._platform_supported():
            raise RuntimeExecutorUnavailable(
                "Direct3D 12 compute runtime is available on Windows only."
            )
        compushady = self._load_compushady()
        prepared_dispatches: list[_PreparedDirectXDispatch] = []
        for node_index, request in enumerate(sequence):
            counts = _workgroup_count(request, target="DirectX", node_index=node_index)
            # D3D12_CS_* limits apply to the DXIL compute pipeline.
            _validate_dispatch_limits(
                counts,
                request.dispatch.workgroup_size,
                target="directx",
                max_count=(65535, 65535, 65535),
                max_size=(1024, 1024, 64),
                max_invocations=1024,
                node_index=node_index,
            )
            if (
                request.dispatch is not None
                and request.dispatch.entry_point is not None
                and request.entry_point is not None
                and request.dispatch.entry_point != request.entry_point
            ):
                raise RuntimeAdapterSetupError(
                    "DirectX runtime entry-point metadata is inconsistent.",
                    details={
                        "target": "directx",
                        "runtime": self.name,
                        "reasonKind": "entry-point-mismatch",
                        "nodeIndex": node_index,
                        "entryPoint": request.entry_point,
                        "dispatchEntryPoint": request.dispatch.entry_point,
                    },
                )
            prepared = (
                *_prepare_directx_buffers(request.buffers),
                *_prepare_directx_constants(request.constants),
            )
            prepared = _validate_directx_register_layout(
                _complete_directx_register_layout(prepared)
            )
            prepared_dispatches.append(
                _PreparedDirectXDispatch(
                    request=request,
                    shader=self._shader_code(request),
                    buffers=prepared,
                    workgroup_count=counts,
                )
            )
        ranged = any(
            view.raw
            or view.byte_offset
            or (view.namespace != "cbv" and view.size != view.allocation_size)
            for node in prepared_dispatches
            for view in node.buffers
        )
        allocation_plan, view_keys = _prepare_sequence_allocations(
            [item.buffers for item in prepared_dispatches],
            target="directx",
            max_allocation_bytes=256 * 1024 * 1024 if ranged else None,
            max_total_allocation_bytes=512 * 1024 * 1024 if ranged else None,
        )
        owned_objects: list[Any] = []
        node_resources: list[list[_DirectXBufferResource]] = []
        computes: list[Any] = []
        try:
            try:
                backend = compushady.get_backend()
                backend_name = _compushady_backend_name(backend)
                if backend_name != "d3d12":
                    raise RuntimeExecutorUnavailable(
                        "compushady must use its Direct3D 12 backend for DXIL dispatch."
                    )
                device = self._select_device(compushady)
                if device is None:
                    raise RuntimeExecutorUnavailable(
                        "No Direct3D 12 compute device is available."
                    )
            except RuntimeExecutorUnavailable:
                raise
            except Exception as exc:
                raise RuntimeAdapterSetupError(
                    f"Direct3D 12 device selection failed: {exc}",
                    details={
                        "target": "directx",
                        "runtime": self.name,
                        "reasonKind": "device-selection-failed",
                    },
                ) from exc

            if ranged:
                from .directx_runtime import execute_buffer_views

                if self._buffer_view_executor is not None:
                    return self._buffer_view_executor(
                        prepared_dispatches, allocation_plan, view_keys, state
                    )
                return execute_buffer_views(
                    prepared_dispatches,
                    allocation_plan,
                    view_keys,
                    state,
                    device=device,
                    timeout_seconds=self.worker_timeout_seconds,
                )

            physical_resources: dict[tuple[Any, ...], _DirectXBufferResource] = {}
            try:
                for allocation in allocation_plan:
                    representative = allocation.views[0]
                    physical_resources[allocation.key] = self._create_buffer_resource(
                        compushady,
                        device,
                        replace(
                            representative,
                            name=allocation.allocation_id,
                            payload=allocation.upload_payload or b"",
                            byte_offset=0,
                            byte_length=representative.allocation_size,
                            upload=allocation.upload_payload is not None,
                        ),
                        owned_objects,
                    )
                for prepared_dispatch in prepared_dispatches:
                    resources = []
                    for prepared in prepared_dispatch.buffers:
                        physical = physical_resources[view_keys[id(prepared)]]
                        resources.append(
                            _DirectXBufferResource(
                                prepared=prepared,
                                upload_buffer=physical.upload_buffer,
                                device_buffer=physical.device_buffer,
                            )
                        )
                    node_resources.append(resources)
            except (RuntimeAdapterSetupError, RuntimeExecutorUnavailable):
                raise
            except Exception as exc:
                raise RuntimeAdapterSetupError(
                    f"DirectX resource creation failed: {exc}",
                    details={
                        "target": "directx",
                        "runtime": self.name,
                        "reasonKind": "resource-creation-failed",
                    },
                ) from exc

            for node_index, (prepared_dispatch, resources) in enumerate(
                zip(prepared_dispatches, node_resources)
            ):
                bound_resources = self._group_compute_resources(resources)
                try:
                    compute = compushady.Compute(
                        prepared_dispatch.shader,
                        cbv=bound_resources["cbv"],
                        srv=bound_resources["srv"],
                        uav=bound_resources["uav"],
                        device=device,
                    )
                    computes.append(compute)
                    owned_objects.append(compute)
                except Exception as exc:
                    raise RuntimeAdapterSetupError(
                        f"DirectX compute pipeline creation failed: {exc}",
                        details={
                            "target": "directx",
                            "runtime": self.name,
                            "reasonKind": "compute-pipeline-creation-failed",
                            "nodeIndex": node_index,
                            "cbvCount": len(bound_resources["cbv"]),
                            "srvCount": len(bound_resources["srv"]),
                            "uavCount": len(bound_resources["uav"]),
                        },
                    ) from exc

            for node_index, (prepared_dispatch, compute) in enumerate(
                zip(prepared_dispatches, computes)
            ):
                try:
                    # compushady's Direct3D dispatch waits on its queue fence.
                    compute.dispatch(*prepared_dispatch.workgroup_count)
                except Exception as exc:
                    raise RuntimeAdapterDispatchError(
                        f"DirectX compute dispatch failed: {exc}",
                        details={
                            "target": "directx",
                            "runtime": self.name,
                            "reasonKind": "dispatch-failed",
                            "nodeIndex": node_index,
                            "workgroupCount": list(prepared_dispatch.workgroup_count),
                        },
                    ) from exc
            return self._read_outputs(
                compushady,
                device,
                [resource for resources in node_resources for resource in resources],
                owned_objects,
            )
        except (
            RuntimeAdapterDispatchError,
            RuntimeAdapterSetupError,
            RuntimeExecutorUnavailable,
        ):
            raise
        except Exception as exc:
            raise RuntimeAdapterDispatchError(
                f"DirectX compute dispatch failed: {exc}",
                details={"target": "directx", "runtime": self.name},
            ) from exc
        finally:
            released: set[int] = set()
            for value in reversed(owned_objects):
                if id(value) in released:
                    continue
                released.add(id(value))
                _release_directx_object(value)
            node_resources.clear()
            computes.clear()

    def _platform_supported(self) -> bool:
        return any(
            self.platform_name.startswith(platform)
            for platform in self.supported_platforms
        )

    def _load_compushady(self) -> Any:
        try:
            return self._module_loader("compushady")
        except Exception as exc:
            raise RuntimeExecutorUnavailable(
                "compushady is unavailable; install the optional 'compushady' "
                "package to run DirectX runtime fixtures."
            ) from exc

    def _select_device(self, compushady: Any) -> Any:
        get_discovered_devices = getattr(compushady, "get_discovered_devices", None)
        if not callable(get_discovered_devices):
            raise RuntimeExecutorUnavailable(
                "compushady does not expose Direct3D device discovery."
            )
        devices = get_discovered_devices()
        if not devices:
            return None

        get_current_device = getattr(compushady, "get_current_device", None)
        if callable(get_current_device):
            return get_current_device()
        get_best_device = getattr(compushady, "get_best_device", None)
        if callable(get_best_device):
            return get_best_device()
        raise RuntimeExecutorUnavailable(
            "compushady does not expose a Direct3D device selector."
        )

    def _shader_code(self, request: NativeRuntimeDispatchRequest) -> bytes:
        if isinstance(request.loaded_artifact, (bytes, bytearray, memoryview)):
            shader = bytes(request.loaded_artifact)
            if shader:
                return shader
        return self.load_artifact(None, None, request.module_path)

    def _create_buffer_resource(
        self,
        compushady: Any,
        device: Any,
        prepared: _PreparedDirectXBuffer,
        owned_objects: list[Any],
    ) -> _DirectXBufferResource:
        upload_buffer = None
        if prepared.upload:
            upload_buffer = compushady.Buffer(
                prepared.allocation_size,
                compushady.HEAP_UPLOAD,
                device=device,
            )
            owned_objects.append(upload_buffer)
            payload = prepared.payload.ljust(prepared.allocation_size, b"\x00")
            upload_buffer.upload(payload)
        device_buffer = compushady.Buffer(
            prepared.allocation_size,
            compushady.HEAP_DEFAULT,
            stride=prepared.stride,
            device=device,
        )
        owned_objects.append(device_buffer)
        if upload_buffer is not None:
            upload_buffer.copy_to(device_buffer)
        return _DirectXBufferResource(
            prepared=prepared,
            upload_buffer=upload_buffer,
            device_buffer=device_buffer,
        )

    def _create_buffer_resources(
        self,
        compushady: Any,
        device: Any,
        prepared_buffers: Sequence[_PreparedDirectXBuffer],
        owned_objects: list[Any],
    ) -> list[_DirectXBufferResource]:
        resources: list[_DirectXBufferResource] = []
        for allocation_id, views in _prepared_allocation_groups(prepared_buffers):
            _validate_directx_allocation_views(allocation_id, views)
            allocation_payload = _prepared_allocation_payload(
                allocation_id,
                views,
                target="directx",
            )
            representative = views[0]
            allocation = replace(
                representative,
                name=allocation_id,
                payload=allocation_payload or b"",
                byte_offset=0,
                byte_length=representative.allocation_size,
                upload=allocation_payload is not None,
            )
            physical = self._create_buffer_resource(
                compushady,
                device,
                allocation,
                owned_objects,
            )
            resources.extend(
                _DirectXBufferResource(
                    prepared=view,
                    upload_buffer=physical.upload_buffer,
                    device_buffer=physical.device_buffer,
                )
                for view in views
            )
        return resources

    def _group_compute_resources(
        self,
        resources: Sequence[_DirectXBufferResource],
    ) -> dict[str, list[Any]]:
        return {
            namespace: [
                resource.device_buffer
                for resource in resources
                if resource.prepared.namespace == namespace
            ]
            for namespace in ("cbv", "srv", "uav")
        }

    def _read_outputs(
        self,
        compushady: Any,
        device: Any,
        resources: Sequence[_DirectXBufferResource],
        owned_objects: list[Any],
    ) -> dict[str, Mapping[str, Any]]:
        outputs: dict[str, Mapping[str, Any]] = {}
        for resource in resources:
            prepared = resource.prepared
            if not (prepared.readback or prepared.observe_input):
                continue
            try:
                readback = compushady.Buffer(
                    prepared.allocation_size,
                    compushady.HEAP_READBACK,
                    device=device,
                )
                owned_objects.append(readback)
                resource.device_buffer.copy_to(readback)
                payload = bytes(readback.readback(prepared.size))
            except Exception as exc:
                raise RuntimeAdapterDispatchError(
                    f"DirectX output readback failed for {prepared.name!r}: {exc}",
                    details={
                        "target": "directx",
                        "runtime": self.name,
                        "reasonKind": "readback-failed",
                        "resource": prepared.name,
                        "binding": prepared.binding_index,
                    },
                ) from exc
            if prepared.observe_input:
                outputs[prepared.output_name or prepared.name] = (
                    _input_observation_readback(
                        payload, prepared.size, len(prepared.payload)
                    )
                )
                continue
            outputs[prepared.output_name or prepared.name] = _buffer_readback(
                payload,
                prepared.dtype,
                prepared.shape,
                target="DirectX",
                encoding=prepared.readback_encoding,
            )
        return outputs


class OpenGLComputeRuntime:
    """Optional headless OpenGL compute runtime for buffer fixtures.

    ModernGL is imported lazily so the runtime remains optional. Context
    creation prefers EGL before allowing ModernGL to choose its platform
    default.
    """

    name = "opengl-compute-runtime"
    supports_input_observations = True

    def __init__(
        self,
        *,
        module_loader: Any | None = None,
        context_factory: Any | None = None,
        context_backends: Sequence[str | None] = ("egl", None),
        require_version: int = 430,
        release_context: bool = True,
    ):
        self._module_loader = module_loader or importlib.import_module
        self._context_factory = context_factory
        self.context_backends = tuple(context_backends)
        self.require_version = int(require_version)
        self.release_context = bool(release_context)

    def is_available(
        self,
        adapter: Any,
        request: RuntimeExecutionRequest,
    ) -> RuntimeExecutorAvailability:
        _ = adapter
        requires_spirv = _opengl_request_requires_spirv(request)
        try:
            moderngl = self._load_moderngl()
        except RuntimeExecutorUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={
                    "reasonKind": "dependency-unavailable",
                    "target": "opengl",
                    "missingPythonModules": ["moderngl"],
                },
            )
        try:
            required_subgroup_width = _opengl_runtime_request_required_subgroup_width(
                request
            )
        except RuntimeAdapterSetupError as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details=dict(exc.details),
            )

        context = None
        try:
            context, backend = self._create_context(moderngl)
            version_code = _opengl_context_version_code(context)
            if version_code < self.require_version:
                return RuntimeExecutorAvailability(
                    False,
                    reason=(
                        "OpenGL compute requires context version "
                        f"{self.require_version}, got {version_code}."
                    ),
                    details={
                        "reasonKind": "opengl-version-unsupported",
                        "target": "opengl",
                        "runtime": self.name,
                        "contextBackend": backend or "default",
                        "requiredVersionCode": self.require_version,
                        "versionCode": version_code,
                    },
                )
            specialization_details: dict[str, Any] = {}
            subgroup_details: dict[str, Any] = {}
            if required_subgroup_width is not None:
                actual_subgroup_width = self._validate_context_subgroup_width(
                    context, required_subgroup_width
                )
                subgroup_details = {
                    "requiredSubgroupWidth": required_subgroup_width,
                    "subgroupWidth": actual_subgroup_width,
                    "subgroupWidthQuery": "GL_SUBGROUP_SIZE_KHR",
                }
            if requires_spirv:
                api = self._load_opengl_spirv_api(context)
                specialization_details = {
                    "specializationMode": "spirv",
                    "specializationEntryPoint": api.specialize_entry_point,
                    "requiredExtension": "GL_ARB_gl_spirv",
                }
        except RuntimeAdapterSetupError as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details=dict(exc.details),
            )
        except _OpenGLSPIRVUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={
                    "target": "opengl",
                    **exc.details,
                },
            )
        except Exception as exc:  # pragma: no cover - depends on local GL loader
            return RuntimeExecutorAvailability(
                False,
                reason=f"OpenGL compute runtime is unavailable: {exc}",
                details={
                    "reasonKind": "opengl-runtime-unavailable",
                    "target": "opengl",
                    "error": str(exc),
                },
            )
        finally:
            if self.release_context:
                _release_opengl_object(context)

        return RuntimeExecutorAvailability(
            True,
            details={
                "reasonKind": "available",
                "target": "opengl",
                "runtime": self.name,
                "contextBackend": backend or "default",
                "versionCode": version_code,
                **specialization_details,
                **subgroup_details,
            },
        )

    def load_artifact(self, adapter: Any, state: Any, module_path: Path) -> str | bytes:
        _ = adapter
        artifact_format = _opengl_state_artifact_format(state)
        is_spirv = artifact_format == "SPIR-V binary" or (
            artifact_format is None and Path(module_path).suffix.lower() == ".spv"
        )
        request = getattr(state, "request", None)
        if (
            request is not None
            and getattr(request, "adapter_contract", None) is not None
        ):
            # GLSL specialization compiles to a binary module before this load.
            is_spirv = is_spirv or _opengl_request_requires_specialization(request)
        if is_spirv:
            try:
                binary = Path(module_path).read_bytes()
            except OSError as exc:
                raise RuntimeAdapterSetupError(
                    f"OpenGL SPIR-V runtime artifact could not be read: {exc}",
                    details={
                        "target": "opengl",
                        "modulePath": str(module_path),
                        "reasonKind": "spirv-artifact-read-failed",
                    },
                ) from exc
            if len(binary) < _OPENGL_SPIRV_HEADER_BYTE_LENGTH or len(binary) % 4:
                raise _opengl_setup_error(
                    "OpenGL SPIR-V runtime artifact must contain a complete, "
                    "word-aligned header.",
                    "spirv-artifact-layout-invalid",
                    modulePath=str(module_path),
                    byteLength=len(binary),
                    minimumByteLength=_OPENGL_SPIRV_HEADER_BYTE_LENGTH,
                )
            if binary[:4] != b"\x03\x02#\x07":
                raise _opengl_setup_error(
                    "OpenGL SPIR-V runtime artifact has an invalid magic word.",
                    "spirv-artifact-magic-invalid",
                    modulePath=str(module_path),
                )
            return binary
        try:
            source = Path(module_path).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RuntimeAdapterSetupError(
                f"OpenGL runtime artifact could not be read: {exc}",
                details={"target": "opengl", "modulePath": str(module_path)},
            ) from exc
        if not source.strip():
            raise RuntimeAdapterSetupError(
                "OpenGL runtime artifact is empty.",
                details={"target": "opengl", "modulePath": str(module_path)},
            )
        return source

    def dispatch(
        self,
        adapter: Any,
        state: Any,
        request: NativeRuntimeDispatchRequest,
    ) -> dict[str, Mapping[str, Any]]:
        return self.dispatch_sequence(adapter, state, (request,))

    def dispatch_sequence(
        self,
        adapter: Any,
        state: Any,
        requests: Sequence[NativeRuntimeDispatchRequest],
    ) -> dict[str, Mapping[str, Any]]:
        """Execute ordered dispatches with allocation IDs scoped to the sequence."""

        _ = adapter
        sequence = _validate_dispatch_sequence_requests(requests, target="opengl")
        moderngl = self._load_moderngl()
        prepared_dispatches: list[_PreparedOpenGLDispatch] = []
        for node_index, request in enumerate(sequence):
            if request.entry_point not in (None, "main"):
                raise RuntimeExecutorUnavailable(
                    "OpenGL compute artifacts expose the selected entry point as main; "
                    f"got {request.entry_point!r}."
                )
            specialization_bindings, uniform_bindings = _partition_opengl_constants(
                request.constants
            )
            prepared_buffers = _prepare_opengl_buffers(request.buffers)
            if not prepared_buffers:
                raise RuntimeExecutorUnavailable(
                    "OpenGL compute runtime requires at least one buffer resource."
                )
            prepared_dispatches.append(
                _PreparedOpenGLDispatch(
                    request=request,
                    shader_artifact=self._shader_artifact(request),
                    buffers=prepared_buffers,
                    specialization_bindings=specialization_bindings,
                    uniform_bindings=uniform_bindings,
                    specializations=_prepare_opengl_specializations(
                        specialization_bindings
                    ),
                    workgroup_count=_workgroup_count(
                        request, target="OpenGL", node_index=node_index
                    ),
                )
            )
        required_subgroup_widths = sorted(
            {
                width
                for prepared in prepared_dispatches
                for width in (
                    _opengl_dispatch_required_subgroup_width(
                        prepared.request, prepared.shader_artifact
                    ),
                )
                if width is not None
            }
        )
        if len(required_subgroup_widths) > 1:
            raise _opengl_setup_error(
                "One OpenGL dispatch sequence cannot require multiple subgroup widths.",
                "subgroup-width-sequence-conflict",
                subgroupWidths=required_subgroup_widths,
            )
        allocation_plan, view_keys = _prepare_sequence_allocations(
            [item.buffers for item in prepared_dispatches],
            target="opengl",
        )

        context = None
        shaders: list[Any] = []
        allocation_buffers: dict[tuple[Any, ...], Any] = {}
        node_resources: list[list[tuple[_PreparedOpenGLBuffer, Any]]] = []
        try:
            try:
                context, backend = self._create_context(moderngl)
            except Exception as exc:
                raise RuntimeAdapterSetupError(
                    f"OpenGL compute context creation failed: {exc}",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "context-creation-failed",
                    },
                ) from exc
            version_code = _opengl_context_version_code(context)
            if version_code < self.require_version:
                raise _opengl_setup_error(
                    "OpenGL compute requires context version "
                    f"{self.require_version}, got {version_code}.",
                    "opengl-version-unsupported",
                    contextBackend=backend or "default",
                    requiredVersionCode=self.require_version,
                    versionCode=version_code,
                )
            if required_subgroup_widths:
                actual_subgroup_width = self._validate_context_subgroup_width(
                    context, required_subgroup_widths[0]
                )
                self._record_subgroup_width_validation(
                    state,
                    required=required_subgroup_widths[0],
                    actual=actual_subgroup_width,
                    backend=backend,
                )

            limits = getattr(context, "info", {})
            if not isinstance(limits, Mapping):
                limits = {}
            for node_index, prepared in enumerate(prepared_dispatches):
                _validate_dispatch_limits(
                    prepared.workgroup_count,
                    prepared.request.dispatch.workgroup_size,
                    target="opengl",
                    max_count=limits.get("GL_MAX_COMPUTE_WORK_GROUP_COUNT"),
                    max_size=limits.get("GL_MAX_COMPUTE_WORK_GROUP_SIZE"),
                    max_invocations=limits.get("GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS"),
                    node_index=node_index,
                )
            _check_opengl_error(context, phase="context")

            try:
                for allocation in allocation_plan:
                    _validate_opengl_context_view_alignment(
                        context,
                        allocation.allocation_id,
                        allocation.views,
                    )
                    allocation_buffers[allocation.key] = self._create_allocation_buffer(
                        context,
                        allocation.upload_payload,
                        allocation.views[0].allocation_size,
                    )
                for prepared_dispatch in prepared_dispatches:
                    resources = [
                        (prepared, allocation_buffers[view_keys[id(prepared)]])
                        for prepared in prepared_dispatch.buffers
                    ]
                    node_resources.append(resources)
            except (RuntimeAdapterSetupError, RuntimeExecutorUnavailable):
                raise
            except Exception as exc:
                raise RuntimeAdapterSetupError(
                    f"OpenGL resource binding failed: {exc}",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "resource-binding-failed",
                    },
                ) from exc

            for node_index, prepared_dispatch in enumerate(prepared_dispatches):
                shader = self._create_sequence_shader(
                    context,
                    state,
                    prepared_dispatch,
                    node_index=node_index,
                )
                shaders.append(shader)
                self._bind_constants(shader, prepared_dispatch.uniform_bindings)

            for node_index, resources in enumerate(node_resources):
                self._bind_sequence_buffer_views(resources, node_index=node_index)

            for node_index, (prepared_dispatch, shader, resources) in enumerate(
                zip(prepared_dispatches, shaders, node_resources)
            ):
                self._bind_sequence_buffer_views(resources, node_index=node_index)
                _check_opengl_error(context, phase="prepare", node_index=node_index)
                try:
                    shader.run(
                        group_x=prepared_dispatch.workgroup_count[0],
                        group_y=prepared_dispatch.workgroup_count[1],
                        group_z=prepared_dispatch.workgroup_count[2],
                    )
                except Exception as exc:
                    raise RuntimeAdapterDispatchError(
                        f"OpenGL compute dispatch failed: {exc}",
                        details={
                            "target": "opengl",
                            "runtime": self.name,
                            "reasonKind": "dispatch-failed",
                            "nodeIndex": node_index,
                            "workgroupCount": list(prepared_dispatch.workgroup_count),
                        },
                    ) from exc
                _check_opengl_error(context, phase="dispatch", node_index=node_index)
                try:
                    context.memory_barrier()
                    finish = getattr(context, "finish", None)
                    if callable(finish):
                        finish()
                except Exception as exc:
                    raise RuntimeAdapterDispatchError(
                        f"OpenGL compute synchronization failed: {exc}",
                        details={
                            "target": "opengl",
                            "runtime": self.name,
                            "reasonKind": "synchronization-failed",
                            "nodeIndex": node_index,
                        },
                    ) from exc
                _check_opengl_error(context, phase="synchronize", node_index=node_index)
            try:
                outputs = self._read_outputs(
                    [resource for resources in node_resources for resource in resources]
                )
                _check_opengl_error(context, phase="readback")
                return outputs
            except RuntimeAdapterDispatchError:
                raise
            except Exception as exc:
                raise RuntimeAdapterDispatchError(
                    f"OpenGL compute output readback failed: {exc}",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "readback-failed",
                    },
                ) from exc
        except (RuntimeAdapterSetupError, RuntimeExecutorUnavailable):
            raise
        except RuntimeAdapterDispatchError:
            raise
        except Exception as exc:
            raise RuntimeAdapterDispatchError(
                f"OpenGL compute dispatch failed: {exc}",
                details={"target": "opengl", "runtime": self.name},
            ) from exc
        finally:
            released: set[int] = set()
            context_to_release = context if self.release_context else None
            for value in (
                *reversed(shaders),
                *reversed(tuple(allocation_buffers.values())),
                context_to_release,
            ):
                if value is None or id(value) in released:
                    continue
                released.add(id(value))
                _release_opengl_object(value)

    def _create_sequence_shader(
        self,
        context: Any,
        state: Any,
        prepared: _PreparedOpenGLDispatch,
        *,
        node_index: int,
    ) -> Any:
        request = prepared.request
        shader = None
        try:
            if _opengl_dispatch_requires_spirv(
                request, prepared.specialization_bindings
            ):
                if not isinstance(prepared.shader_artifact, bytes):
                    raise _opengl_setup_error(
                        "OpenGL SPIR-V execution requires a compiled binary artifact.",
                        "spirv-artifact-required",
                        nodeIndex=node_index,
                        modulePath=str(request.module_path),
                    )
                api = self._load_opengl_spirv_api(context)
                shader = self._create_spirv_shader(
                    api,
                    prepared.shader_artifact,
                    prepared.specializations,
                    entry_point=request.entry_point or "main",
                )
                self._record_specialization_application(
                    state,
                    prepared.specializations,
                    uniform_count=len(prepared.uniform_bindings),
                    entry_point=request.entry_point or "main",
                    api=api,
                )
                return shader
            if not isinstance(prepared.shader_artifact, str):
                raise _opengl_setup_error(
                    "OpenGL source runtime dispatch requires a GLSL text artifact.",
                    "glsl-source-artifact-required",
                    nodeIndex=node_index,
                    modulePath=str(request.module_path),
                )
            return context.compute_shader(prepared.shader_artifact)
        except _OpenGLSPIRVUnavailable as exc:
            _release_opengl_object(shader)
            raise RuntimeAdapterSetupError(
                str(exc),
                details={"target": "opengl", "nodeIndex": node_index, **exc.details},
            ) from exc
        except RuntimeAdapterSetupError:
            _release_opengl_object(shader)
            raise
        except Exception as exc:
            _release_opengl_object(shader)
            raise RuntimeAdapterSetupError(
                f"OpenGL compute shader compilation or linking failed: {exc}",
                details={
                    "target": "opengl",
                    "runtime": self.name,
                    "reasonKind": "shader-compilation-or-linking-failed",
                    "nodeIndex": node_index,
                },
            ) from exc

    def _bind_sequence_buffer_views(
        self,
        resources: Sequence[tuple[_PreparedOpenGLBuffer, Any]],
        *,
        node_index: int | None = None,
    ) -> None:
        for prepared, buffer in resources:
            try:
                self._bind_buffer_view(buffer, prepared)
            except Exception as exc:
                details: dict[str, Any] = {
                    "target": "opengl",
                    "runtime": self.name,
                    "reasonKind": "resource-binding-failed",
                    "resource": prepared.name,
                    "binding": prepared.binding_index,
                    "allocationId": _prepared_allocation_id(prepared),
                }
                if node_index is not None:
                    details["nodeIndex"] = node_index
                raise RuntimeAdapterSetupError(
                    f"OpenGL resource binding failed for {prepared.name!r}: {exc}",
                    details=details,
                ) from exc

    def _query_context_subgroup_width(self, context: Any) -> int:
        extensions = {
            str(extension) for extension in getattr(context, "extensions", ()) or ()
        }
        if _OPENGL_SUBGROUP_EXTENSION not in extensions:
            raise _opengl_setup_error(
                "OpenGL exact subgroup-width execution requires "
                f"{_OPENGL_SUBGROUP_EXTENSION}.",
                "subgroup-extension-unavailable",
                requiredExtension=_OPENGL_SUBGROUP_EXTENSION,
                extensionAvailable=False,
            )
        try:
            gl = self._module_loader("OpenGL.GL")
        except Exception as exc:
            raise _opengl_setup_error(
                "PyOpenGL is required to query the OpenGL subgroup width.",
                "dependency-unavailable",
                missingPythonModules=["PyOpenGL"],
                hostQuery="GL_SUBGROUP_SIZE_KHR",
            ) from exc
        get_integer = getattr(gl, "glGetIntegerv", None)
        if not _opengl_entry_point_available(get_integer):
            raise _opengl_setup_error(
                "OpenGL subgroup-width query entry point is unavailable.",
                "subgroup-query-unavailable",
                hostQuery="GL_SUBGROUP_SIZE_KHR",
                missingEntryPoints=["glGetIntegerv"],
            )
        token = int(getattr(gl, "GL_SUBGROUP_SIZE_KHR", _OPENGL_SUBGROUP_SIZE_KHR))
        try:
            value = get_integer(token)
            item = getattr(value, "item", None)
            if callable(item):
                value = item()
            elif isinstance(value, Sequence) and not isinstance(
                value, (str, bytes, bytearray)
            ):
                value = value[0] if value else 0
            width = int(value)
        except Exception as exc:
            raise _opengl_setup_error(
                "OpenGL subgroup-width query failed.",
                "subgroup-query-failed",
                hostQuery="GL_SUBGROUP_SIZE_KHR",
                queryToken=token,
                error=str(exc),
            ) from exc
        if width <= 0 or width > 128 or width & (width - 1):
            raise _opengl_setup_error(
                "OpenGL reported an invalid subgroup width.",
                "subgroup-query-invalid",
                hostQuery="GL_SUBGROUP_SIZE_KHR",
                subgroupWidth=width,
            )
        return width

    def _validate_context_subgroup_width(self, context: Any, required: int) -> int:
        actual = self._query_context_subgroup_width(context)
        if actual != required:
            raise _opengl_setup_error(
                f"OpenGL artifact requires subgroup width {required}, but the "
                f"current device reports {actual}.",
                "subgroup-width-mismatch",
                requiredSubgroupWidth=required,
                subgroupWidth=actual,
                hostQuery="GL_SUBGROUP_SIZE_KHR",
                mismatchBehavior="reject-before-dispatch",
            )
        return actual

    def _record_subgroup_width_validation(
        self,
        state: Any,
        *,
        required: int,
        actual: int,
        backend: str | None,
    ) -> None:
        details = {
            "target": "opengl",
            "runtime": self.name,
            "contextBackend": backend or "default",
            "requiredSubgroupWidth": required,
            "subgroupWidth": actual,
            "hostQuery": "GL_SUBGROUP_SIZE_KHR",
        }
        state_details = getattr(state, "details", None)
        if isinstance(state_details, dict):
            state_details["openglSubgroupWidth"] = details
        record_step = getattr(state, "record_step", None)
        if callable(record_step):
            record_step(
                "validate",
                "validate-opengl-subgroup-width",
                details=details,
            )

    def _load_moderngl(self) -> Any:
        try:
            return self._module_loader("moderngl")
        except Exception as exc:
            raise RuntimeExecutorUnavailable(
                "ModernGL is unavailable; install the optional 'moderngl' package "
                "to run OpenGL runtime fixtures."
            ) from exc

    def _load_opengl_spirv_api(self, context: Any) -> _OpenGLSPIRVAPI:
        version_code = int(getattr(context, "version_code", 0) or 0)
        extensions = {
            str(extension) for extension in getattr(context, "extensions", ()) or ()
        }
        extension_available = "GL_ARB_gl_spirv" in extensions
        if version_code < 460 and not extension_available:
            raise _OpenGLSPIRVUnavailable(
                "OpenGL SPIR-V specialization requires OpenGL 4.6 or the "
                "GL_ARB_gl_spirv extension.",
                details={
                    "reasonKind": "opengl-spirv-capability-unavailable",
                    "requiredExtension": "GL_ARB_gl_spirv",
                    "versionCode": version_code,
                    "extensionAvailable": False,
                },
            )

        try:
            gl = self._module_loader("OpenGL.GL")
        except Exception as exc:
            raise _OpenGLSPIRVUnavailable(
                "PyOpenGL is required to load and specialize OpenGL SPIR-V modules.",
                details={
                    "reasonKind": "dependency-unavailable",
                    "missingPythonModules": ["PyOpenGL"],
                    "requiredExtension": "GL_ARB_gl_spirv",
                },
            ) from exc
        try:
            gl_spirv = self._module_loader("OpenGL.GL.ARB.gl_spirv")
        except Exception:
            gl_spirv = None

        _read_opengl_version(gl)
        specialize_shader = None
        specialize_entry_point = None
        arb_specialize = getattr(gl_spirv, "glSpecializeShaderARB", None)
        if extension_available and _opengl_entry_point_available(arb_specialize):
            specialize_shader = arb_specialize
            specialize_entry_point = "glSpecializeShaderARB"
        core_specialize = getattr(gl, "glSpecializeShader", None)
        if (
            specialize_shader is None
            and version_code >= 460
            and _opengl_entry_point_available(core_specialize)
        ):
            specialize_shader = core_specialize
            specialize_entry_point = "glSpecializeShader"
        if specialize_shader is None:
            # The context already confirmed the capability above, through its
            # extension list or its version. PyOpenGL can still report the
            # entry point missing when a false first extension lookup was
            # cached for this context, so resolve it from the platform
            # instead of trusting that lookup. The shader compile status is
            # still checked after the call, as with the PyOpenGL entry point.
            names = []
            if extension_available:
                names.append("glSpecializeShaderARB")
            if version_code >= 460:
                names.append("glSpecializeShader")
            resolved = self._resolve_opengl_specialize_shader(names)
            if resolved is not None:
                specialize_shader, specialize_entry_point = resolved

        required_entry_points = (
            "glShaderBinary",
            "glCreateShader",
            "glGetShaderiv",
            "glGetShaderInfoLog",
            "glCreateProgram",
            "glAttachShader",
            "glLinkProgram",
            "glGetProgramiv",
            "glGetProgramInfoLog",
            "glUseProgram",
            "glDispatchCompute",
            "glDeleteProgram",
            "glDeleteShader",
        )
        missing_entry_points = [
            name
            for name in required_entry_points
            if not _opengl_entry_point_available(getattr(gl, name, None))
        ]
        if specialize_shader is None:
            missing_entry_points.append(
                "glSpecializeShaderARB"
                if extension_available and version_code < 460
                else "glSpecializeShader"
            )
        if missing_entry_points:
            raise _OpenGLSPIRVUnavailable(
                "OpenGL SPIR-V specialization entry points are unavailable: "
                + ", ".join(missing_entry_points)
                + ".",
                details={
                    "reasonKind": "opengl-spirv-entry-points-unavailable",
                    "requiredExtension": "GL_ARB_gl_spirv",
                    "versionCode": version_code,
                    "extensionAvailable": extension_available,
                    "missingEntryPoints": missing_entry_points,
                },
            )

        binary_format = getattr(gl, "GL_SHADER_BINARY_FORMAT_SPIR_V", None)
        if binary_format is None and gl_spirv is not None:
            binary_format = getattr(
                gl_spirv, "GL_SHADER_BINARY_FORMAT_SPIR_V_ARB", None
            )
        if binary_format is None:
            raise _OpenGLSPIRVUnavailable(
                "OpenGL SPIR-V shader binary format token is unavailable.",
                details={
                    "reasonKind": "opengl-spirv-token-unavailable",
                    "requiredExtension": "GL_ARB_gl_spirv",
                    "missingTokens": ["GL_SHADER_BINARY_FORMAT_SPIR_V"],
                },
            )
        return _OpenGLSPIRVAPI(
            gl=gl,
            specialize_shader=specialize_shader,
            specialize_entry_point=str(specialize_entry_point),
            binary_format=int(binary_format),
        )

    def _resolve_opengl_specialize_shader(
        self, names: Sequence[str]
    ) -> tuple[Any, str] | None:
        """The specialize entry point from the platform, or ``None``.

        Only called for names the current context already confirmed, through
        the GL_ARB_gl_spirv extension or OpenGL 4.6, so a non null address is
        the driver entry point for a capability it advertises.
        """
        try:
            platform = self._module_loader("OpenGL.platform")
            get_procedure = platform.PLATFORM.getExtensionProcedure
        except Exception:
            return None
        function_type = (
            ctypes.WINFUNCTYPE
            if sys.platform == "win32" and hasattr(ctypes, "WINFUNCTYPE")
            else ctypes.CFUNCTYPE
        )
        signature = function_type(
            None,
            ctypes.c_uint,
            ctypes.c_char_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        )
        for name in names:
            try:
                address = get_procedure(name.encode("utf-8"))
            except Exception:
                continue
            if address:
                return signature(address), name
        return None

    def _create_spirv_shader(
        self,
        api: _OpenGLSPIRVAPI,
        binary: bytes,
        specializations: Sequence[_PreparedOpenGLSpecialization],
        *,
        entry_point: str,
    ) -> _OpenGLSPIRVComputeShader:
        gl = api.gl
        shader = 0
        program = 0
        try:
            shader = int(gl.glCreateShader(gl.GL_COMPUTE_SHADER))
            if not shader:
                raise _opengl_setup_error(
                    "OpenGL could not create a compute shader for SPIR-V.",
                    "spirv-shader-creation-failed",
                )
            shader_handles = (ctypes.c_uint * 1)(shader)
            binary_buffer = (ctypes.c_ubyte * len(binary)).from_buffer_copy(binary)
            try:
                gl.glShaderBinary(
                    1,
                    shader_handles,
                    api.binary_format,
                    binary_buffer,
                    len(binary),
                )
            except Exception as exc:
                raise _opengl_setup_error(
                    f"OpenGL SPIR-V shader binary loading failed: {exc}",
                    "spirv-shader-binary-load-failed",
                ) from exc

            constant_ids = (ctypes.c_uint * len(specializations))(
                *(item.constant_id for item in specializations)
            )
            constant_values = (ctypes.c_uint * len(specializations))(
                *(item.encoded_word for item in specializations)
            )
            try:
                api.specialize_shader(
                    shader,
                    entry_point.encode("utf-8"),
                    len(specializations),
                    constant_ids if specializations else None,
                    constant_values if specializations else None,
                )
            except Exception as exc:
                raise _opengl_setup_error(
                    f"OpenGL SPIR-V shader specialization failed: {exc}",
                    "shader-specialization-failed",
                    entryPoint=entry_point,
                    specializationConstants=[
                        item.to_json() for item in specializations
                    ],
                ) from exc
            if not _opengl_status(gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS)):
                raise _opengl_setup_error(
                    "OpenGL SPIR-V shader specialization failed: "
                    + _opengl_info_log(gl.glGetShaderInfoLog(shader)),
                    "shader-specialization-failed",
                    entryPoint=entry_point,
                    specializationConstants=[
                        item.to_json() for item in specializations
                    ],
                )

            program = int(gl.glCreateProgram())
            if not program:
                raise _opengl_setup_error(
                    "OpenGL could not create a program for specialized SPIR-V.",
                    "spirv-program-creation-failed",
                )
            gl.glAttachShader(program, shader)
            gl.glLinkProgram(program)
            if not _opengl_status(gl.glGetProgramiv(program, gl.GL_LINK_STATUS)):
                raise _opengl_setup_error(
                    "OpenGL specialized SPIR-V program linking failed: "
                    + _opengl_info_log(gl.glGetProgramInfoLog(program)),
                    "spirv-program-linking-failed",
                    entryPoint=entry_point,
                )
            return _OpenGLSPIRVComputeShader(
                api,
                shader=shader,
                program=program,
            )
        except Exception:
            if program:
                try:
                    gl.glDeleteProgram(program)
                except Exception:
                    pass
            if shader:
                try:
                    gl.glDeleteShader(shader)
                except Exception:
                    pass
            raise

    def _record_specialization_application(
        self,
        state: Any,
        specializations: Sequence[_PreparedOpenGLSpecialization],
        *,
        uniform_count: int,
        entry_point: str,
        api: _OpenGLSPIRVAPI,
    ) -> None:
        if state is None:
            return
        details = {
            "mode": "spirv-specialization",
            "entryPoint": entry_point,
            "specializationEntryPoint": api.specialize_entry_point,
            "appliedConstantCount": len(specializations),
            "uniformConstantCount": uniform_count,
            "appliedConstants": [item.to_json() for item in specializations],
        }
        state_details = getattr(state, "details", None)
        if isinstance(state_details, dict):
            state_details["openglSpecialization"] = details
        record_step = getattr(state, "record_step", None)
        if callable(record_step):
            record_step(
                "specialize",
                "specialize-opengl-spirv",
                details={
                    "target": "opengl",
                    "entryPoint": entry_point,
                    "specializationEntryPoint": api.specialize_entry_point,
                    "appliedConstantIds": [
                        item.constant_id for item in specializations
                    ],
                    "appliedConstantCount": len(specializations),
                    "uniformConstantCount": uniform_count,
                },
            )

    def _create_context(self, moderngl: Any) -> tuple[Any, str | None]:
        if self._context_factory is not None:
            return self._context_factory(moderngl), None

        failures = []
        for backend in self.context_backends:
            kwargs = {"require": self.require_version}
            if backend is not None:
                kwargs["backend"] = backend
            try:
                return moderngl.create_standalone_context(**kwargs), backend
            except Exception as exc:
                failures.append(f"{backend or 'default'}: {exc}")
        raise RuntimeExecutorUnavailable(
            "No headless OpenGL compute context could be created ("
            + "; ".join(failures)
            + ")."
        )

    def _shader_artifact(self, request: NativeRuntimeDispatchRequest) -> str | bytes:
        if isinstance(request.loaded_artifact, (str, bytes)):
            return request.loaded_artifact
        return self.load_artifact(None, None, request.module_path)

    def _create_buffer(self, context: Any, prepared: _PreparedOpenGLBuffer) -> Any:
        payload = _prepared_allocation_payload(
            _prepared_allocation_id(prepared),
            (prepared,),
            target="opengl",
        )
        buffer = self._create_allocation_buffer(
            context,
            payload,
            prepared.allocation_size,
        )
        try:
            self._bind_buffer_view(buffer, prepared)
        except Exception:
            _release_opengl_object(buffer)
            raise
        return buffer

    def _create_buffer_resources(
        self,
        context: Any,
        prepared_buffers: Sequence[_PreparedOpenGLBuffer],
    ) -> list[tuple[_PreparedOpenGLBuffer, Any]]:
        resources: list[tuple[_PreparedOpenGLBuffer, Any]] = []
        for allocation_id, views in _prepared_allocation_groups(prepared_buffers):
            _validate_opengl_allocation_views(allocation_id, views)
            _validate_opengl_context_view_alignment(context, allocation_id, views)
            payload = _prepared_allocation_payload(
                allocation_id,
                views,
                target="opengl",
            )
            buffer = self._create_allocation_buffer(
                context,
                payload,
                views[0].allocation_size,
            )
            try:
                for view in views:
                    try:
                        self._bind_buffer_view(buffer, view)
                    except Exception as exc:
                        raise RuntimeAdapterSetupError(
                            f"OpenGL resource binding failed for {view.name!r}: {exc}",
                            details={
                                "target": "opengl",
                                "runtime": self.name,
                                "reasonKind": "resource-binding-failed",
                                "resource": view.name,
                                "binding": view.binding_index,
                                "allocationId": allocation_id,
                            },
                        ) from exc
            except Exception:
                _release_opengl_object(buffer)
                raise
            resources.extend((view, buffer) for view in views)
        return resources

    @staticmethod
    def _create_allocation_buffer(
        context: Any,
        payload: bytes | None,
        allocation_size: int,
    ) -> Any:
        if payload is not None:
            return context.buffer(payload)
        return context.buffer(reserve=allocation_size)

    @staticmethod
    def _bind_buffer_view(buffer: Any, prepared: _PreparedOpenGLBuffer) -> None:
        if prepared.resource_kind in {"constant-buffer", "uniform"}:
            bind = buffer.bind_to_uniform_block
        else:
            bind = buffer.bind_to_storage_buffer
        if prepared.byte_offset == 0 and prepared.size == prepared.allocation_size:
            bind(prepared.binding_index)
            return
        bind(
            prepared.binding_index,
            offset=prepared.byte_offset,
            size=prepared.size,
        )

    def _bind_constants(self, shader: Any, constants: Mapping[str, Any]) -> None:
        for name, binding in constants.items():
            if binding.value is None:
                raise RuntimeAdapterSetupError(
                    f"OpenGL runtime constant {name!r} has no bound value.",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "constant-value-missing",
                        "constant": name,
                    },
                )
            set_uniform = getattr(shader, "set_uniform", None)
            if callable(set_uniform):
                set_uniform(name, binding)
                continue
            try:
                uniform = shader[name]
            except (KeyError, TypeError) as exc:
                raise RuntimeAdapterSetupError(
                    f"OpenGL runtime constant {name!r} is not an active uniform.",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "active-uniform-missing",
                        "constant": name,
                    },
                ) from exc
            value = binding.value
            if isinstance(value, list):
                value = tuple(value)
            try:
                uniform.value = value
            except Exception as exc:
                raise RuntimeAdapterSetupError(
                    f"OpenGL runtime constant {name!r} could not be bound: {exc}",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "constant-binding-failed",
                        "constant": name,
                    },
                ) from exc

    def _read_outputs(
        self,
        resources: Sequence[tuple[_PreparedOpenGLBuffer, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        outputs: dict[str, Mapping[str, Any]] = {}
        for prepared, buffer in resources:
            if not (prepared.readback or prepared.observe_input):
                continue
            if prepared.byte_offset:
                payload = bytes(
                    buffer.read(size=prepared.size, offset=prepared.byte_offset)
                )
            else:
                payload = bytes(buffer.read(size=prepared.size))
            if len(payload) != prepared.size:
                raise RuntimeAdapterDispatchError(
                    f"OpenGL output readback for {prepared.name!r} returned "
                    f"{len(payload)} bytes; expected {prepared.size}.",
                    details={
                        "target": "opengl",
                        "runtime": self.name,
                        "reasonKind": "readback-size-mismatch",
                        "resource": prepared.name,
                        "expectedByteLength": prepared.size,
                        "actualByteLength": len(payload),
                    },
                )
            if prepared.observe_input:
                outputs[prepared.output_name or prepared.name] = (
                    _input_observation_readback(
                        payload, prepared.size, len(prepared.payload)
                    )
                )
                continue
            outputs[prepared.output_name or prepared.name] = _buffer_readback(
                payload,
                prepared.dtype,
                prepared.shape,
                target="OpenGL",
                encoding=prepared.readback_encoding,
            )
        return outputs


_VK_PORTABILITY_ENUMERATION = "VK_KHR_portability_enumeration"
_VK_PORTABILITY_SUBSET = "VK_KHR_portability_subset"
_VK_GET_PHYSICAL_DEVICE_PROPERTIES_2 = "VK_KHR_get_physical_device_properties2"


def _vulkan_extension_names(properties: Any) -> set[str]:
    return {str(item.extensionName) for item in properties or ()}


def _vulkan_driver_missing(vk: Any, exc: Exception) -> bool:
    # The loader reports VK_ERROR_INCOMPATIBLE_DRIVER when it finds no driver at all,
    # portability drivers included once portability enumeration is requested.
    incompatible_driver = getattr(vk, "VkErrorIncompatibleDriver", None)
    return isinstance(incompatible_driver, type) and isinstance(
        exc, incompatible_driver
    )


def _vulkan_device_name(vk: Any, physical_device: Any) -> str | None:
    get_properties = getattr(vk, "vkGetPhysicalDeviceProperties", None)
    if not callable(get_properties):
        return None
    name = getattr(get_properties(physical_device), "deviceName", None)
    return str(name) if name else None


class VulkanComputeRuntime:
    """Reference Vulkan compute runtime for simple storage-buffer fixtures.

    The driver is optional. It imports the Python ``vulkan`` binding lazily and
    reports structured unavailability when the binding, Vulkan loader, or a
    compute-capable device is unavailable.
    """

    name = "vulkan-compute-runtime"

    def __init__(
        self,
        *,
        module_loader: Any | None = None,
        application_name: str = "CrossTL Runtime Verification",
        timeout_ns: int = 10_000_000_000,
    ):
        self._module_loader = module_loader or importlib.import_module
        self.application_name = application_name
        self.timeout_ns = int(timeout_ns)

    def is_available(
        self,
        adapter: Any,
        request: RuntimeExecutionRequest,
    ) -> RuntimeExecutorAvailability:
        _ = adapter, request
        try:
            vk = self._load_vulkan()
        except RuntimeExecutorUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={
                    "reasonKind": "dependency-unavailable",
                    "target": "vulkan",
                    "missingPythonModules": ["vulkan"],
                },
            )

        instance = None
        portability = False
        try:
            portability = self._portability_enumeration_available(vk)
            instance = self._create_instance(vk)
            physical_device, queue_family = self._select_compute_device(vk, instance)
            device_name = _vulkan_device_name(vk, physical_device)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            reason_kind = "vulkan-runtime-unavailable"
            if portability and instance is None and not _vulkan_driver_missing(vk, exc):
                reason_kind = "portability-enumeration-failed"
            return RuntimeExecutorAvailability(
                False,
                reason=f"Vulkan runtime is unavailable: {error}",
                details={
                    "reasonKind": reason_kind,
                    "target": "vulkan",
                    "error": error,
                    "portabilityEnumeration": portability,
                },
            )
        finally:
            if instance is not None:
                self._destroy_instance(vk, instance)

        return RuntimeExecutorAvailability(
            True,
            details={
                "reasonKind": "available",
                "target": "vulkan",
                "runtime": self.name,
                "physicalDevice": device_name or str(physical_device),
                "queueFamilyIndex": queue_family,
                "portabilityEnumeration": portability,
            },
        )

    def load_artifact(self, adapter: Any, state: Any, module_path: Path) -> bytes:
        _ = adapter, state
        try:
            code = Path(module_path).read_bytes()
        except OSError as exc:
            raise RuntimeAdapterSetupError(
                f"Vulkan runtime artifact could not be read: {exc}",
                details={"target": "vulkan", "modulePath": str(module_path)},
            ) from exc
        if len(code) % 4:
            raise RuntimeAdapterSetupError(
                "Vulkan runtime artifacts must contain word-aligned SPIR-V bytes.",
                details={
                    "target": "vulkan",
                    "modulePath": str(module_path),
                    "byteLength": len(code),
                },
            )
        return code

    def dispatch(
        self,
        adapter: Any,
        state: Any,
        request: NativeRuntimeDispatchRequest,
    ) -> dict[str, Mapping[str, Any]]:
        _ = adapter, state
        vk = self._load_vulkan()
        shader_code = self._shader_code(request)
        prepared_buffers = _prepare_vulkan_buffers(request.buffers)
        workgroup_count = _workgroup_count(request)
        if not prepared_buffers:
            raise RuntimeExecutorUnavailable(
                "Vulkan compute runtime requires at least one storage buffer."
            )

        context = _VulkanDispatchContext(
            vk=vk,
            runtime=self,
            shader_code=shader_code,
            entry_point=request.entry_point or "main",
            buffers=prepared_buffers,
            workgroup_count=workgroup_count,
            workgroup_size=request.dispatch.workgroup_size,
        )
        return context.run()

    def _load_vulkan(self) -> Any:
        try:
            return self._module_loader("vulkan")
        except Exception as exc:
            raise RuntimeExecutorUnavailable(
                "Python Vulkan bindings are unavailable; install the optional "
                "'vulkan' package to run Vulkan runtime fixtures."
            ) from exc

    def _shader_code(self, request: NativeRuntimeDispatchRequest) -> bytes:
        if isinstance(request.loaded_artifact, bytes):
            return request.loaded_artifact
        if isinstance(request.loaded_artifact, bytearray):
            return bytes(request.loaded_artifact)
        return self.load_artifact(None, None, request.module_path)

    def _create_instance(self, vk: Any) -> Any:
        application_info = vk.VkApplicationInfo(
            sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=self.application_name,
            applicationVersion=1,
            pEngineName="CrossTL",
            engineVersion=1,
            apiVersion=vulkan_versions.packed(vulkan_versions.instance_version(vk)),
        )
        options: dict[str, Any] = {}
        instance_extensions = self._instance_extension_names(vk)
        if _VK_PORTABILITY_ENUMERATION in instance_extensions:
            # Portability drivers such as MoltenVK are only enumerated on request.
            extensions = [_VK_PORTABILITY_ENUMERATION]
            if _VK_GET_PHYSICAL_DEVICE_PROPERTIES_2 in instance_extensions:
                # VK_KHR_portability_subset requires it on a Vulkan 1.0 instance.
                extensions.append(_VK_GET_PHYSICAL_DEVICE_PROPERTIES_2)
            options = {
                "flags": vk.VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR,
                "enabledExtensionCount": len(extensions),
                "ppEnabledExtensionNames": extensions,
            }
        create_info = vk.VkInstanceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pApplicationInfo=application_info,
            **options,
        )
        return vk.vkCreateInstance(create_info, None)

    def _portability_enumeration_available(self, vk: Any) -> bool:
        return _VK_PORTABILITY_ENUMERATION in self._instance_extension_names(vk)

    def _instance_extension_names(self, vk: Any) -> set[str]:
        enumerate_extensions = getattr(
            vk, "vkEnumerateInstanceExtensionProperties", None
        )
        if not callable(enumerate_extensions):
            return set()
        return _vulkan_extension_names(enumerate_extensions(None))

    def _destroy_instance(self, vk: Any, instance: Any) -> None:
        destroy = getattr(vk, "vkDestroyInstance", None)
        if callable(destroy):
            destroy(instance, None)

    def _select_compute_device(self, vk: Any, instance: Any) -> tuple[Any, int]:
        devices = vk.vkEnumeratePhysicalDevices(instance)
        for physical_device in devices:
            families = vk.vkGetPhysicalDeviceQueueFamilyProperties(physical_device)
            for index, family in enumerate(families):
                if int(family.queueFlags) & int(vk.VK_QUEUE_COMPUTE_BIT):
                    return physical_device, index
        raise RuntimeExecutorUnavailable(
            "No Vulkan physical device exposes a compute queue family."
        )


class _VulkanDispatchContext:
    def __init__(
        self,
        *,
        vk: Any,
        runtime: VulkanComputeRuntime,
        shader_code: bytes,
        entry_point: str,
        buffers: Sequence[_PreparedVulkanBuffer],
        workgroup_count: tuple[int, int, int],
        workgroup_size: Sequence[int] | None = None,
    ):
        self.vk = vk
        self.runtime = runtime
        self.shader_code = shader_code
        self.entry_point = entry_point
        self.buffers = tuple(buffers)
        self.workgroup_count = workgroup_count
        self.workgroup_size = workgroup_size
        self.instance = None
        self.physical_device = None
        self.queue_family = None
        self.device = None
        self.queue = None
        self.shader_module = None
        self.descriptor_set_layout = None
        self.pipeline_layout = None
        self.pipeline = None
        self.descriptor_pool = None
        self.descriptor_set = None
        self.command_pool = None
        self.command_buffer = None
        self.fence = None
        self.resources: list[_VulkanBufferResource] = []

    def run(self) -> dict[str, Mapping[str, Any]]:
        try:
            self._create_device_context()
            self._create_shader_module()
            self._create_buffers()
            self._create_descriptors()
            self._create_pipeline()
            self._record_and_submit()
            return self._read_outputs()
        except (RuntimeExecutorUnavailable, RuntimeAdapterSetupError):
            raise
        except RuntimeAdapterDispatchError:
            raise
        except Exception as exc:  # pragma: no cover - depends on local Vulkan driver
            raise RuntimeAdapterDispatchError(
                f"Vulkan compute dispatch failed: {exc}",
                details={"target": "vulkan", "runtime": self.runtime.name},
            ) from exc
        finally:
            self._cleanup()

    def _create_device_context(self) -> None:
        vk = self.vk
        self.instance = self.runtime._create_instance(vk)
        self.physical_device, self.queue_family = self.runtime._select_compute_device(
            vk, self.instance
        )
        # Keep the properties alive: cffi frees it, and its nested limits, once unreferenced.
        properties = vk.vkGetPhysicalDeviceProperties(self.physical_device)
        vulkan_versions.check_spirv_version(
            self.shader_code, vulkan_versions.instance_version(vk), properties
        )
        limits = properties.limits
        _validate_dispatch_limits(
            self.workgroup_count,
            self.workgroup_size,
            target="vulkan",
            max_count=tuple(limits.maxComputeWorkGroupCount),
            max_size=tuple(limits.maxComputeWorkGroupSize),
            max_invocations=limits.maxComputeWorkGroupInvocations,
        )
        priority = [1.0]
        queue_info = vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
            queueCount=1,
            pQueuePriorities=priority,
        )
        extensions = []
        enumerate_extensions = getattr(vk, "vkEnumerateDeviceExtensionProperties", None)
        if callable(enumerate_extensions) and _VK_PORTABILITY_SUBSET in (
            _vulkan_extension_names(enumerate_extensions(self.physical_device, None))
        ):
            # The Vulkan spec requires enabling this extension whenever a device exposes it.
            extensions.append(_VK_PORTABILITY_SUBSET)
        device_info = vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount=1,
            pQueueCreateInfos=[queue_info],
            enabledExtensionCount=len(extensions),
            ppEnabledExtensionNames=extensions,
        )
        self.device = vk.vkCreateDevice(self.physical_device, device_info, None)
        self.queue = vk.vkGetDeviceQueue(self.device, self.queue_family, 0)

    def _create_shader_module(self) -> None:
        vk = self.vk
        create_info = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=len(self.shader_code),
            pCode=self.shader_code,
        )
        self.shader_module = vk.vkCreateShaderModule(self.device, create_info, None)

    def _create_buffers(self) -> None:
        for prepared in self.buffers:
            self.resources.append(self._create_buffer(prepared))

    def _create_buffer(self, prepared: _PreparedVulkanBuffer) -> _VulkanBufferResource:
        vk = self.vk
        create_info = vk.VkBufferCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size=max(prepared.size, 1),
            usage=_vulkan_buffer_usage(vk, prepared.resource_kind),
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
        )
        buffer_handle = vk.vkCreateBuffer(self.device, create_info, None)
        requirements = vk.vkGetBufferMemoryRequirements(self.device, buffer_handle)
        memory_type = self._find_memory_type(
            int(requirements.memoryTypeBits),
            int(vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            | int(vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
        )
        allocation = vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize=requirements.size,
            memoryTypeIndex=memory_type,
        )
        memory = vk.vkAllocateMemory(self.device, allocation, None)
        vk.vkBindBufferMemory(self.device, buffer_handle, memory, 0)
        self._write_memory(memory, prepared.payload)
        return _VulkanBufferResource(
            prepared=prepared, buffer=buffer_handle, memory=memory
        )

    def _find_memory_type(self, type_bits: int, required_flags: int) -> int:
        properties = self.vk.vkGetPhysicalDeviceMemoryProperties(self.physical_device)
        for index in range(int(properties.memoryTypeCount)):
            if not (type_bits & (1 << index)):
                continue
            flags = int(properties.memoryTypes[index].propertyFlags)
            if flags & required_flags == required_flags:
                return index
        raise RuntimeExecutorUnavailable(
            "No host-visible Vulkan memory type is available for runtime buffers."
        )

    def _write_memory(self, memory: Any, payload: bytes) -> None:
        if not payload:
            return
        pointer = self.vk.vkMapMemory(self.device, memory, 0, len(payload), 0)
        try:
            _write_mapped_memory(pointer, payload)
        finally:
            self.vk.vkUnmapMemory(self.device, memory)

    def _read_memory(self, memory: Any, size: int) -> bytes:
        pointer = self.vk.vkMapMemory(self.device, memory, 0, size, 0)
        try:
            return _read_mapped_memory(pointer, size)
        finally:
            self.vk.vkUnmapMemory(self.device, memory)

    def _create_descriptors(self) -> None:
        set_indices = {buffer.set_index for buffer in self.buffers}
        if set_indices != {0}:
            raise RuntimeExecutorUnavailable(
                "Vulkan compute runtime currently supports a single descriptor set 0."
            )
        vk = self.vk
        bindings = [
            vk.VkDescriptorSetLayoutBinding(
                binding=buffer.binding_index,
                descriptorType=_vulkan_descriptor_type(vk, buffer.resource_kind),
                descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            )
            for buffer in self.buffers
        ]
        layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=len(bindings),
            pBindings=bindings,
        )
        self.descriptor_set_layout = vk.vkCreateDescriptorSetLayout(
            self.device, layout_info, None
        )
        descriptor_counts: dict[Any, int] = {}
        for buffer in self.buffers:
            descriptor_type = _vulkan_descriptor_type(vk, buffer.resource_kind)
            descriptor_counts[descriptor_type] = (
                descriptor_counts.get(descriptor_type, 0) + 1
            )
        pool_sizes = [
            vk.VkDescriptorPoolSize(type=descriptor_type, descriptorCount=count)
            for descriptor_type, count in descriptor_counts.items()
        ]
        pool_info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets=1,
            poolSizeCount=len(pool_sizes),
            pPoolSizes=pool_sizes,
        )
        self.descriptor_pool = vk.vkCreateDescriptorPool(self.device, pool_info, None)
        allocate_info = vk.VkDescriptorSetAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool=self.descriptor_pool,
            descriptorSetCount=1,
            pSetLayouts=[self.descriptor_set_layout],
        )
        self.descriptor_set = vk.vkAllocateDescriptorSets(self.device, allocate_info)[0]
        writes = []
        for resource in self.resources:
            buffer_info = vk.VkDescriptorBufferInfo(
                buffer=resource.buffer,
                offset=0,
                range=max(resource.prepared.size, 1),
            )
            writes.append(
                vk.VkWriteDescriptorSet(
                    sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    dstSet=self.descriptor_set,
                    dstBinding=resource.prepared.binding_index,
                    descriptorCount=1,
                    descriptorType=_vulkan_descriptor_type(
                        vk, resource.prepared.resource_kind
                    ),
                    pBufferInfo=[buffer_info],
                )
            )
        vk.vkUpdateDescriptorSets(self.device, len(writes), writes, 0, None)

    def _create_pipeline(self) -> None:
        vk = self.vk
        layout_info = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=[self.descriptor_set_layout],
        )
        self.pipeline_layout = vk.vkCreatePipelineLayout(self.device, layout_info, None)
        stage_info = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            module=self.shader_module,
            pName=self.entry_point,
        )
        pipeline_info = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,
            layout=self.pipeline_layout,
        )
        pipelines = vk.vkCreateComputePipelines(
            self.device,
            getattr(vk, "VK_NULL_HANDLE", None),
            1,
            [pipeline_info],
            None,
        )
        self.pipeline = _first_vulkan_handle(pipelines)

    def _record_and_submit(self) -> None:
        vk = self.vk
        pool_info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.queue_family,
        )
        self.command_pool = vk.vkCreateCommandPool(self.device, pool_info, None)
        allocate_info = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=self.command_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        )
        self.command_buffer = vk.vkAllocateCommandBuffers(self.device, allocate_info)[0]
        begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
        )
        vk.vkBeginCommandBuffer(self.command_buffer, begin_info)
        vk.vkCmdBindPipeline(
            self.command_buffer,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pipeline,
        )
        vk.vkCmdBindDescriptorSets(
            self.command_buffer,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pipeline_layout,
            0,
            1,
            [self.descriptor_set],
            0,
            None,
        )
        vk.vkCmdDispatch(self.command_buffer, *self.workgroup_count)
        vk.vkEndCommandBuffer(self.command_buffer)
        fence_info = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
        self.fence = vk.vkCreateFence(self.device, fence_info, None)
        submit_info = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount=1,
            pCommandBuffers=[self.command_buffer],
        )
        vk.vkQueueSubmit(self.queue, 1, [submit_info], self.fence)
        vk.vkWaitForFences(self.device, 1, [self.fence], True, self.runtime.timeout_ns)

    def _read_outputs(self) -> dict[str, Mapping[str, Any]]:
        outputs: dict[str, Mapping[str, Any]] = {}
        for resource in self.resources:
            prepared = resource.prepared
            if not prepared.readback:
                continue
            payload = self._read_memory(resource.memory, prepared.size)
            outputs[prepared.output_name or prepared.name] = _buffer_readback(
                payload,
                prepared.dtype,
                prepared.shape,
                target="Vulkan",
                encoding=prepared.readback_encoding,
            )
        return outputs

    def _cleanup(self) -> None:
        vk = self.vk
        device = self.device
        if device is not None:
            wait_idle = getattr(vk, "vkDeviceWaitIdle", None)
            if callable(wait_idle):
                try:
                    wait_idle(device)
                except Exception:
                    pass
        _vk_destroy(vk, "vkDestroyFence", device, self.fence)
        _vk_destroy(vk, "vkDestroyCommandPool", device, self.command_pool)
        _vk_destroy(vk, "vkDestroyPipeline", device, self.pipeline)
        _vk_destroy(vk, "vkDestroyPipelineLayout", device, self.pipeline_layout)
        _vk_destroy(vk, "vkDestroyDescriptorPool", device, self.descriptor_pool)
        _vk_destroy(
            vk,
            "vkDestroyDescriptorSetLayout",
            device,
            self.descriptor_set_layout,
        )
        _vk_destroy(vk, "vkDestroyShaderModule", device, self.shader_module)
        for resource in reversed(self.resources):
            _vk_destroy(vk, "vkDestroyBuffer", device, resource.buffer)
            free_memory = getattr(vk, "vkFreeMemory", None)
            if (
                callable(free_memory)
                and device is not None
                and resource.memory is not None
            ):
                free_memory(device, resource.memory, None)
        _vk_destroy(vk, "vkDestroyDevice", None, device)
        if self.instance is not None:
            self.runtime._destroy_instance(vk, self.instance)


def _vk_destroy(vk: Any, name: str, owner: Any, handle: Any) -> None:
    if handle is None:
        return
    destroy = getattr(vk, name, None)
    if not callable(destroy):
        return
    if owner is None:
        destroy(handle, None)
    else:
        destroy(owner, handle, None)


def _first_vulkan_handle(handles: Any) -> Any:
    if isinstance(handles, (str, bytes, bytearray)):
        return handles
    try:
        return handles[0]
    except (IndexError, TypeError, KeyError):
        return handles


def _write_mapped_memory(mapped: Any, payload: bytes) -> None:
    try:
        view = memoryview(mapped)
    except TypeError:
        ctypes.memmove(mapped, payload, len(payload))
        return

    try:
        byte_view = view.cast("B") if view.format != "B" else view
        byte_view[: len(payload)] = payload
    finally:
        view.release()


def _read_mapped_memory(mapped: Any, size: int) -> bytes:
    try:
        view = memoryview(mapped)
    except TypeError:
        return ctypes.string_at(mapped, size)

    try:
        byte_view = view.cast("B") if view.format != "B" else view
        return byte_view[:size].tobytes()
    finally:
        view.release()


def _compushady_backend_name(backend: Any) -> str:
    value = getattr(backend, "name", None) or getattr(backend, "__name__", None)
    if value is None and isinstance(backend, str):
        value = backend
    return str(value or "").strip().lower().rsplit(".", 1)[-1]


def _release_directx_object(value: Any) -> None:
    if value is None:
        return
    for method_name in ("release", "close"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            return


def _prepared_allocation_id(prepared: Any) -> str:
    allocation_id = getattr(prepared, "allocation_id", None)
    if isinstance(allocation_id, str) and allocation_id:
        return allocation_id
    namespace = getattr(prepared, "namespace", None) or getattr(
        prepared, "resource_kind", None
    )
    return (
        f"binding:{namespace or 'buffer'}:" f"{prepared.binding_index}:{prepared.name}"
    )


def _prepared_allocation_groups(
    prepared_buffers: Sequence[Any],
) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    groups: dict[tuple[str, Any], list[Any]] = {}
    display_ids: dict[tuple[str, Any], str] = {}
    for index, prepared in enumerate(prepared_buffers):
        explicit_id = getattr(prepared, "allocation_id", None)
        if isinstance(explicit_id, str) and explicit_id:
            key = ("allocation", explicit_id)
        else:
            key = ("binding", index)
        groups.setdefault(key, []).append(prepared)
        display_ids.setdefault(key, _prepared_allocation_id(prepared))
    return tuple((display_ids[key], tuple(views)) for key, views in groups.items())


def _prepared_allocation_payload(
    allocation_id: str,
    views: Sequence[Any],
    *,
    target: str,
) -> bytes | None:
    allocation_sizes = {view.allocation_size for view in views}
    error = _directx_setup_error if target == "directx" else _opengl_setup_error
    target_name = {"directx": "DirectX", "opengl": "OpenGL"}[target]
    if len(allocation_sizes) != 1:
        raise error(
            f"{target_name} shared allocation views disagree on allocation size.",
            "allocation-size-conflict",
            allocationId=allocation_id,
            allocationByteLengths=sorted(allocation_sizes),
            views=[_prepared_allocation_view_payload(view) for view in views],
        )
    allocation_size = next(iter(allocation_sizes))
    uploads = [view for view in views if view.upload]
    if not uploads:
        return None

    def checked_range(view: Any) -> tuple[int, int]:
        start = view.byte_offset
        end = start + len(view.payload)
        if start < 0 or len(view.payload) > view.size or end > allocation_size:
            raise error(
                f"{target_name} allocation upload exceeds its resource view.",
                "allocation-upload-out-of-bounds",
                allocationId=allocation_id,
                binding=_prepared_allocation_view_payload(view),
                uploadByteLength=len(view.payload),
            )
        return start, end

    if len(uploads) == 1:
        view = uploads[0]
        start, end = checked_range(view)
        if start == 0:
            return bytes(view.payload).ljust(allocation_size, b"\x00")
        return bytes(start) + bytes(view.payload) + bytes(allocation_size - end)

    # Only the endpoints of uploaded ranges can change the owner of a byte.
    # Split there, so even a large buffer needs at most two indices per view.
    edges = sorted(
        {
            edge
            for view in uploads
            for edge in (view.byte_offset, view.byte_offset + len(view.payload))
        }
    )
    positions = {edge: index for index, edge in enumerate(edges)}
    owners: list[str | None] = [None] * (len(edges) - 1)
    payload = bytearray(allocation_size)
    for view in uploads:
        start, end = checked_range(view)
        first, last = positions[start], positions[end]
        conflicts = set()
        for index in range(first, last):
            owner = owners[index]
            if owner is not None:
                left, right = edges[index], edges[index + 1]
                if payload[left:right] != view.payload[left - start : right - start]:
                    conflicts.add(owner)
            owners[index] = view.name
        if conflicts:
            raise error(
                f"{target_name} shared allocation has conflicting upload values.",
                "allocation-upload-conflict",
                allocationId=allocation_id,
                binding=_prepared_allocation_view_payload(view),
                conflictingBindings=sorted(value for value in conflicts if value),
                targetConstraint="overlapping-upload-bytes",
            )
        payload[start:end] = view.payload
    return bytes(payload)


def _validate_directx_allocation_views(
    allocation_id: str,
    views: Sequence[_PreparedDirectXBuffer],
    *,
    validate_writes: bool = True,
    allow_constant_reuse: bool = False,
) -> None:
    if len(views) < 2:
        return
    if any(view.namespace == "cbv" for view in views):
        if allow_constant_reuse and all(view.namespace == "cbv" for view in views):
            layouts = {
                (view.dtype, view.stride, view.byte_offset, view.size) for view in views
            }
            if len(layouts) != 1 or any(view.byte_offset % 256 for view in views):
                raise _directx_setup_error(
                    "DirectX sequential constant-buffer views require the same layout and range.",
                    "allocation-layout-incompatible",
                    allocationId=allocation_id,
                    views=[_prepared_allocation_view_payload(view) for view in views],
                    targetConstraint="constant-buffer-view-layout",
                )
            return
        raise _directx_setup_error(
            "DirectX constant-buffer allocations cannot be shared with another binding.",
            "unsupported-shared-allocation",
            allocationId=allocation_id,
            views=[_prepared_allocation_view_payload(view) for view in views],
            targetConstraint="constant-buffer-resource-class",
        )
    layouts = {(view.dtype, view.stride) for view in views}
    if len(layouts) != 1:
        raise _directx_setup_error(
            "DirectX shared allocation views require the same structured-buffer layout.",
            "allocation-layout-incompatible",
            allocationId=allocation_id,
            layouts=[
                {"dtype": dtype, "byteStride": stride}
                for dtype, stride in sorted(layouts)
            ],
            views=[_prepared_allocation_view_payload(view) for view in views],
            targetConstraint="structured-buffer-view-layout",
        )
    if validate_writes:
        _validate_prepared_writable_overlaps(
            allocation_id,
            views,
            target="directx",
        )


def _validate_opengl_allocation_views(
    allocation_id: str,
    views: Sequence[_PreparedOpenGLBuffer],
    *,
    validate_writes: bool = True,
) -> None:
    if len(views) < 2:
        return
    namespaces = {
        "uniform" if view.resource_kind in {"constant-buffer", "uniform"} else "storage"
        for view in views
    }
    if len(namespaces) != 1:
        raise _opengl_setup_error(
            "OpenGL shared allocations cannot mix uniform and storage bindings.",
            "allocation-resource-class-incompatible",
            allocationId=allocation_id,
            views=[_prepared_allocation_view_payload(view) for view in views],
            targetConstraint="buffer-binding-target",
        )
    for left_index, left in enumerate(views):
        for right in views[left_index + 1 :]:
            if not _prepared_views_overlap(left, right) or left.dtype == right.dtype:
                continue
            raise _opengl_setup_error(
                "OpenGL overlapping allocation views require the same scalar layout.",
                "allocation-layout-incompatible",
                allocationId=allocation_id,
                views=[
                    _prepared_allocation_view_payload(left),
                    _prepared_allocation_view_payload(right),
                ],
                targetConstraint="overlapping-buffer-view-layout",
            )
    if validate_writes:
        _validate_prepared_writable_overlaps(
            allocation_id,
            views,
            target="opengl",
        )


def _validate_opengl_context_view_alignment(
    context: Any,
    allocation_id: str,
    views: Sequence[_PreparedOpenGLBuffer],
) -> None:
    info = getattr(context, "info", None)
    context_info = info if isinstance(info, Mapping) else {}
    for view in views:
        if view.byte_offset == 0:
            continue
        if view.resource_kind in {"constant-buffer", "uniform"}:
            field = "GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT"
        else:
            field = "GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT"
        alignment = context_info.get(field, 1)
        if (
            not isinstance(alignment, int)
            or isinstance(alignment, bool)
            or alignment <= 0
        ):
            alignment = 1
        if view.byte_offset % alignment == 0:
            continue
        raise _opengl_setup_error(
            "OpenGL allocation view does not satisfy the context offset alignment.",
            "allocation-view-misaligned",
            allocationId=allocation_id,
            binding=_prepared_allocation_view_payload(view),
            alignmentBytes=alignment,
            contextLimit=field,
            targetConstraint="buffer-range-offset-alignment",
        )


def _validate_prepared_writable_overlaps(
    allocation_id: str,
    views: Sequence[Any],
    *,
    target: str,
) -> None:
    error = _directx_setup_error if target == "directx" else _opengl_setup_error
    target_name = {"directx": "DirectX", "opengl": "OpenGL"}[target]
    for left_index, left in enumerate(views):
        for right in views[left_index + 1 :]:
            if not left.writable or not right.writable:
                continue
            if not _prepared_views_overlap(left, right):
                continue
            raise error(
                f"{target_name} shared allocation has overlapping writable views.",
                "allocation-write-conflict",
                allocationId=allocation_id,
                views=[
                    _prepared_allocation_view_payload(left),
                    _prepared_allocation_view_payload(right),
                ],
                targetConstraint="overlapping-writable-views",
            )


def _prepared_views_overlap(left: Any, right: Any) -> bool:
    left_end = left.byte_offset + left.size
    right_end = right.byte_offset + right.size
    return left.byte_offset < right_end and right.byte_offset < left_end


def _prepare_sequence_allocations(
    prepared_nodes: Sequence[Sequence[Any]],
    *,
    target: str,
    max_allocation_bytes: int | None = None,
    max_total_allocation_bytes: int | None = None,
) -> tuple[tuple[_PreparedSequenceAllocation, ...], Mapping[int, tuple[Any, ...]]]:
    groups: dict[tuple[Any, ...], list[Any]] = {}
    display_ids: dict[tuple[Any, ...], str] = {}
    view_keys: dict[int, tuple[Any, ...]] = {}
    validate = (
        _validate_directx_allocation_views
        if target == "directx"
        else _validate_opengl_allocation_views
    )

    for node_index, prepared_buffers in enumerate(prepared_nodes):
        node_groups: dict[tuple[Any, ...], list[Any]] = {}
        for view_index, prepared in enumerate(prepared_buffers):
            if prepared.allocation_explicit:
                key = ("allocation", _prepared_allocation_id(prepared))
            else:
                key = ("binding", node_index, view_index)
            groups.setdefault(key, []).append(prepared)
            node_groups.setdefault(key, []).append(prepared)
            display_ids.setdefault(key, _prepared_allocation_id(prepared))
            view_keys[id(prepared)] = key
        for key, views in node_groups.items():
            validate(display_ids[key], views)

    # Bound the physical footprint before constructing any merged host payload.
    sizes = {
        key: max(view.allocation_size for view in views)
        for key, views in groups.items()
    }
    error = _directx_setup_error if target == "directx" else _opengl_setup_error
    if max_allocation_bytes is not None:
        for key, size in sizes.items():
            if size > max_allocation_bytes:
                raise error(
                    "Native allocation exceeds its bounded execution limit.",
                    "allocation-size-limit",
                    allocationId=display_ids[key],
                    allocationByteLength=size,
                    maxBufferBytes=max_allocation_bytes,
                )
    if (
        max_total_allocation_bytes is not None
        and sum(sizes.values()) > max_total_allocation_bytes
    ):
        raise error(
            "Native allocations exceed the bounded request size limit.",
            "request-size-limit",
            allocationByteLength=sum(sizes.values()),
            maxAllocationBytes=max_total_allocation_bytes,
        )

    allocations = []
    for key, views in groups.items():
        allocation_id = display_ids[key]
        if target == "directx":
            # Per-node validation above still rejects simultaneous CBV aliases.
            _validate_directx_allocation_views(
                allocation_id, views, validate_writes=False, allow_constant_reuse=True
            )
        else:
            validate(allocation_id, views, validate_writes=False)
        allocations.append(
            _PreparedSequenceAllocation(
                key=key,
                allocation_id=allocation_id,
                views=tuple(views),
                upload_payload=_prepared_allocation_payload(
                    allocation_id,
                    views,
                    target=target,
                ),
            )
        )
    return tuple(allocations), view_keys


def _validate_dispatch_sequence_requests(
    requests: Sequence[NativeRuntimeDispatchRequest],
    *,
    target: str,
) -> tuple[NativeRuntimeDispatchRequest, ...]:
    sequence = tuple(requests)
    error = _directx_setup_error if target == "directx" else _opengl_setup_error
    target_name = {"directx": "DirectX", "opengl": "OpenGL"}[target]
    if not sequence:
        raise error(
            f"{target_name} runtime dispatch sequence must contain at least one request.",
            "dispatch-sequence-empty",
        )
    for node_index, request in enumerate(sequence):
        request_target = str(getattr(request, "target", "")).strip().lower()
        if request_target != target:
            raise error(
                f"{target_name} runtime dispatch sequence contains a target mismatch.",
                "target-mismatch",
                nodeIndex=node_index,
                expectedTarget=target,
                requestTarget=request_target or None,
            )
        artifact = getattr(request, "artifact", None)
        artifact_target = (
            artifact.get("target") if isinstance(artifact, Mapping) else None
        )
        if (
            isinstance(artifact_target, str)
            and artifact_target.strip()
            and artifact_target.strip().lower() != target
        ):
            raise error(
                f"{target_name} runtime artifact target does not match its sequence.",
                "artifact-target-mismatch",
                nodeIndex=node_index,
                expectedTarget=target,
                artifactTarget=artifact_target,
            )
    return sequence


def _prepared_allocation_view_payload(view: Any) -> dict[str, Any]:
    payload = {
        "name": view.name,
        "binding": view.binding_index,
        "byteOffset": view.byte_offset,
        "byteLength": view.size,
        "readback": view.readback,
        "writable": view.writable,
    }
    namespace = getattr(view, "namespace", None)
    if namespace is not None:
        payload["namespace"] = namespace
    resource_kind = getattr(view, "resource_kind", None)
    if resource_kind is not None:
        payload["resourceKind"] = resource_kind
    if getattr(view, "raw", False):
        payload["bufferViewKind"] = "raw"
        payload["format"] = "R32_TYPELESS"
    return payload


def _prepare_directx_buffers(
    bindings: Mapping[str, NativeRuntimeBufferBinding],
) -> tuple[_PreparedDirectXBuffer, ...]:
    prepared = []
    for name, binding in bindings.items():
        _validate_input_observation_binding(binding)
        resource = binding.binding
        readback = _binding_requires_readback(binding)
        namespace = _directx_resource_namespace(name, binding)
        binding_value = resource.binding
        if binding_value is None:
            binding_value = resource.index
        if binding_value is None:
            raise _directx_setup_error(
                f"DirectX compute runtime requires an explicit register for {name}.",
                "register-missing",
                resource=name,
                namespace=namespace,
            )
        binding_index = _directx_int_field(
            binding_value,
            field_name="binding",
            resource=name,
            register_prefix=namespace[0],
        )
        set_index = _directx_int_field(
            resource.set,
            field_name="set",
            resource=name,
            default=0,
        )
        if set_index != 0:
            raise _directx_setup_error(
                "DirectX compute runtime supports register space zero only.",
                "unsupported-register-space",
                resource=name,
                namespace=namespace,
                binding=binding_index,
                registerSpace=set_index,
            )
        if namespace == "cbv" and readback:
            raise _directx_setup_error(
                "DirectX constant buffers cannot be runtime output resources.",
                "unsupported-output-resource",
                resource=name,
                namespace=namespace,
                binding=binding_index,
            )

        dtype = _normalize_directx_dtype(binding.dtype, resource=name)
        readback_encoding = _buffer_readback_encoding(binding, dtype)
        try:
            shape = tuple(int(value) for value in binding.shape)
        except (TypeError, ValueError) as exc:
            raise _directx_setup_error(
                f"DirectX runtime buffer {name!r} has an invalid shape.",
                "invalid-buffer-shape",
                resource=name,
            ) from exc
        if any(value < 0 for value in shape):
            raise _directx_setup_error(
                f"DirectX runtime buffer {name!r} has a negative shape dimension.",
                "invalid-buffer-shape",
                resource=name,
                shape=list(shape),
            )
        element_count = _native_buffer_element_count(binding)
        if element_count <= 0:
            raise _directx_setup_error(
                f"DirectX runtime buffer {name!r} has no addressable elements.",
                "buffer-size-missing",
                resource=name,
                shape=list(shape),
            )
        payload_size = element_count * _dtype_size(dtype)
        if binding.value is None:
            payload = b""
        else:
            try:
                payload = _native_buffer_payload(
                    binding,
                    dtype,
                    expected_count=element_count,
                    target="DirectX",
                )
            except (RuntimeExecutorUnavailable, struct.error) as exc:
                raise _directx_setup_error(
                    f"DirectX runtime buffer {name!r} could not be packed: {exc}",
                    "buffer-packing-failed",
                    resource=name,
                    dtype=dtype,
                    shape=list(shape),
                ) from exc

        stride = _directx_buffer_stride(binding, namespace, dtype, payload_size)
        _native_storage_record_alignment(
            binding,
            target="directx",
            dtype=dtype,
            payload_size=payload_size,
            stride=stride,
        )
        (
            allocation_id,
            byte_offset,
            byte_length,
            requested_allocation_size,
        ) = _native_buffer_allocation_view(
            binding,
            payload_size=payload_size,
            target="directx",
            alignment=(
                4
                if namespace != "cbv" and stride == 0
                else stride or _dtype_size(dtype)
            ),
            allow_padding=namespace == "cbv",
        )
        raw = namespace != "cbv" and stride == 0
        if raw and (byte_offset % 16 or byte_length % 4):
            raise _directx_setup_error(
                "DirectX raw views require a 16-byte offset and a whole number of 32-bit words.",
                "raw-buffer-view-misaligned",
                resource=name,
                byteOffset=byte_offset,
                byteLength=byte_length,
                offsetAlignmentBytes=16,
                elementSizeBytes=4,
            )
        if namespace == "cbv":
            block_size = _scalar_block_size(
                binding,
                target="directx",
                dtype=dtype,
                payload_size=payload_size,
            )
            allocation_size = _align_to(max(requested_allocation_size, block_size), 256)
        else:
            allocation_size = requested_allocation_size
        if namespace == "cbv" and byte_offset % 256:
            raise _directx_setup_error(
                "DirectX constant-buffer view offsets must be 256-byte aligned.",
                "allocation-view-misaligned",
                resource=name,
                allocationId=allocation_id,
                byteOffset=byte_offset,
                byteLength=byte_length,
                allocationByteLength=allocation_size,
                coordinates={
                    "set": resource.set,
                    "binding": resource.binding,
                    "index": resource.index,
                },
                targetConstraint="constant-buffer-offset-alignment",
                alignmentBytes=256,
            )
        prepared.append(
            _PreparedDirectXBuffer(
                name=name,
                namespace=namespace,
                binding_index=binding_index,
                dtype=dtype,
                shape=shape,
                source=binding.source,
                readback=readback,
                output_name=_runtime_value_name(binding),
                payload=payload,
                allocation_size=allocation_size,
                stride=stride,
                allocation_id=allocation_id,
                byte_offset=byte_offset,
                byte_length=byte_length,
                upload=binding.value is not None,
                writable=namespace == "uav",
                allocation_explicit=binding.allocation is not None,
                readback_encoding=readback_encoding,
                raw=raw,
                observe_input=binding.observe_input,
            )
        )
    return tuple(
        sorted(
            prepared,
            key=lambda item: (
                {"cbv": 0, "srv": 1, "uav": 2}[item.namespace],
                item.binding_index,
            ),
        )
    )


def _prepare_directx_constants(
    bindings: Mapping[str, Any],
) -> tuple[_PreparedDirectXBuffer, ...]:
    grouped: dict[int, list[_DirectXConstantValue]] = {}
    for name, binding in bindings.items():
        metadata = _directx_constant_metadata(binding)
        mechanism = str(metadata.get("mechanism") or "").strip().lower()
        constant_kind = str(binding.constant.kind or "").strip().lower()
        if mechanism in {"compiled", "compiled-literal", "static"} or (
            not mechanism
            and constant_kind in {
                "scalar-constant",
                "compile-time-constant",
                "static-constant",
            }
        ):
            _validate_directx_compiled_constant(name, binding)
            continue
        if not mechanism and constant_kind in {"constant-buffer", "cbv", "uniform"}:
            mechanism = "constant-buffer"
        if mechanism not in {"constant-buffer", "cbv"}:
            raise _directx_setup_error(
                f"DirectX runtime constant {name!r} has no supported binding mechanism.",
                "unsupported-constant-binding",
                constant=name,
                constantKind=binding.constant.kind,
            )

        binding_value = metadata.get("binding", metadata.get("register"))
        if binding_value is None:
            raise _directx_setup_error(
                f"DirectX runtime constant {name!r} requires a CBV register.",
                "constant-register-missing",
                constant=name,
            )
        binding_index = _directx_int_field(
            binding_value,
            field_name="binding",
            resource=name,
            register_prefix="b",
        )
        set_index = _directx_int_field(
            metadata.get("set", metadata.get("space")),
            field_name="set",
            resource=name,
            default=0,
        )
        if set_index != 0:
            raise _directx_setup_error(
                "DirectX runtime constants support register space zero only.",
                "unsupported-register-space",
                constant=name,
                namespace="cbv",
                binding=binding_index,
                registerSpace=set_index,
            )
        byte_offset = _directx_int_field(
            metadata.get("byteOffset", metadata.get("offset")),
            field_name="byteOffset",
            resource=name,
            default=0,
        )
        if byte_offset % 4:
            raise _directx_setup_error(
                f"DirectX runtime constant {name!r} must be four-byte aligned.",
                "constant-offset-invalid",
                constant=name,
                byteOffset=byte_offset,
            )
        dtype = _normalize_directx_dtype(binding.constant.dtype, resource=name)
        values = _flatten_values(binding.value)
        if not values:
            raise _directx_setup_error(
                f"DirectX runtime constant {name!r} has no bound value.",
                "constant-value-missing",
                constant=name,
            )
        try:
            payload = _pack_values(
                binding.value,
                dtype,
                expected_count=len(values),
                target="DirectX",
            )
        except (RuntimeExecutorUnavailable, struct.error) as exc:
            raise _directx_setup_error(
                f"DirectX runtime constant {name!r} could not be packed: {exc}",
                "constant-packing-failed",
                constant=name,
                dtype=dtype,
            ) from exc
        grouped.setdefault(binding_index, []).append(
            _DirectXConstantValue(
                name=name,
                binding_index=binding_index,
                byte_offset=byte_offset,
                dtype=dtype,
                payload=payload,
            )
        )

    prepared = []
    for binding_index, constants in sorted(grouped.items()):
        ranges: list[tuple[int, int, str]] = []
        payload_size = max(
            value.byte_offset + len(value.payload) for value in constants
        )
        payload = bytearray(payload_size)
        for value in sorted(constants, key=lambda item: (item.byte_offset, item.name)):
            start = value.byte_offset
            end = start + len(value.payload)
            overlap = next(
                (
                    existing_name
                    for existing_start, existing_end, existing_name in ranges
                    if start < existing_end and end > existing_start
                ),
                None,
            )
            if overlap is not None:
                raise _directx_setup_error(
                    "DirectX runtime constants have overlapping CBV byte ranges.",
                    "constant-layout-overlap",
                    namespace="cbv",
                    binding=binding_index,
                    constant=value.name,
                    overlaps=overlap,
                )
            payload[start:end] = value.payload
            ranges.append((start, end, value.name))
        names = ", ".join(value.name for value in constants)
        prepared.append(
            _PreparedDirectXBuffer(
                name=f"constants[{names}]",
                namespace="cbv",
                binding_index=binding_index,
                dtype="uint32",
                shape=(),
                source="constant",
                readback=False,
                output_name=None,
                payload=bytes(payload),
                allocation_size=_align_to(payload_size, 256),
            )
        )
    return tuple(prepared)


def _validate_directx_register_layout(
    prepared: Sequence[_PreparedDirectXBuffer],
) -> tuple[_PreparedDirectXBuffer, ...]:
    result = []
    for namespace in ("cbv", "srv", "uav"):
        resources = sorted(
            (item for item in prepared if item.namespace == namespace),
            key=lambda item: item.binding_index,
        )
        indices = [item.binding_index for item in resources]
        if len(indices) != len(set(indices)):
            duplicates = sorted(
                {index for index in indices if indices.count(index) > 1}
            )
            raise _directx_setup_error(
                f"DirectX runtime has duplicate {namespace.upper()} registers.",
                "duplicate-register-binding",
                namespace=namespace,
                bindings=indices,
                duplicateBindings=duplicates,
            )
        expected = list(range(len(indices)))
        if indices != expected:
            raise _directx_setup_error(
                "compushady requires contiguous DirectX registers starting at zero.",
                "sparse-register-layout",
                namespace=namespace,
                bindings=indices,
                expectedBindings=expected,
            )
        result.extend(resources)
    return tuple(result)


def _complete_directx_register_layout(
    prepared: Sequence[_PreparedDirectXBuffer],
) -> tuple[_PreparedDirectXBuffer, ...]:
    completed = list(prepared)
    for namespace in ("cbv", "srv", "uav"):
        resources = [item for item in prepared if item.namespace == namespace]
        indices = [item.binding_index for item in resources]
        if len(indices) != len(set(indices)):
            continue
        max_binding = max(indices, default=-1)
        descriptor_count = max_binding + 1
        if descriptor_count > _DIRECTX_MAX_PADDED_DESCRIPTOR_COUNT:
            raise _directx_setup_error(
                "DirectX sparse register layout exceeds the descriptor padding limit.",
                "descriptor-padding-limit-exceeded",
                namespace=namespace,
                bindings=sorted(indices),
                requiredDescriptorCount=descriptor_count,
                maxDescriptorCount=_DIRECTX_MAX_PADDED_DESCRIPTOR_COUNT,
            )
        bound_indices = set(indices)
        for binding_index in range(max_binding):
            if binding_index in bound_indices:
                continue
            allocation_size = 256 if namespace == "cbv" else 4
            completed.append(
                _PreparedDirectXBuffer(
                    name=f"__crosstl_descriptor_gap_{namespace}{binding_index}",
                    namespace=namespace,
                    binding_index=binding_index,
                    dtype="uint32",
                    shape=(1,),
                    source="descriptor-gap",
                    readback=False,
                    output_name=None,
                    payload=b"\x00" * 4,
                    allocation_size=allocation_size,
                    stride=0 if namespace == "cbv" else 4,
                )
            )
    return tuple(completed)


def _directx_resource_namespace(
    name: str,
    binding: NativeRuntimeBufferBinding,
) -> str:
    resource = binding.binding
    kind = str(resource.kind or "buffer").strip().lower().replace("_", "-")
    if kind in {"constant-buffer", "constantbuffer", "uniform", "cbv"}:
        return "cbv"
    if kind in {"srv", "shader-resource", "read-only-buffer"}:
        namespace = "srv"
    elif kind in {"uav", "unordered-access", "read-write-buffer"}:
        namespace = "uav"
    elif kind in {"buffer", "storage-buffer"}:
        namespace = ""
    else:
        raise _directx_setup_error(
            f"DirectX compute runtime supports buffer resources only: {name}.",
            "unsupported-resource-kind",
            resource=name,
            resourceKind=resource.kind,
        )

    type_name = str(resource.type_name or "").strip()
    normalized_type = re.sub(r"\s+", "", type_name).lower()
    type_namespace = None
    if normalized_type:
        if any(
            marker in normalized_type
            for marker in (
                "rwstructuredbuffer",
                "rwbyteaddressbuffer",
                "rwbuffer<",
                "appendstructuredbuffer",
                "consumestructuredbuffer",
                "rasterizerordered",
            )
        ):
            type_namespace = "uav"
        elif any(
            marker in normalized_type
            for marker in ("structuredbuffer", "byteaddressbuffer", "buffer<")
        ):
            type_namespace = "srv"

    access = str(resource.access or "").strip().lower().replace("-", "_")
    access_namespace = None
    if access in {"write", "read_write", "readwrite"}:
        access_namespace = "uav"
    elif access in {"read", "read_only", "readonly"}:
        access_namespace = "srv"

    inferred = namespace or type_namespace or access_namespace
    if _binding_requires_readback(binding):
        if inferred == "srv":
            raise _directx_setup_error(
                f"DirectX output resource {name!r} is reflected as read-only.",
                "resource-access-mismatch",
                resource=name,
                resourceKind=resource.kind,
                access=resource.access,
                type=resource.type_name,
            )
        return "uav"
    return inferred or "srv"


def _directx_buffer_stride(
    binding: NativeRuntimeBufferBinding,
    namespace: str,
    dtype: str,
    payload_size: int,
) -> int:
    resource = binding.binding
    metadata = {**dict(resource.metadata), **dict(binding.metadata)}
    type_name = str(resource.type_name or "").strip()
    normalized_type = re.sub(r"\s+", "", type_name).lower()
    if namespace == "cbv":
        return 0
    if normalized_type in {"byteaddressbuffer", "rwbyteaddressbuffer"}:
        if any(
            type(metadata[key]) is not int or metadata[key] != 0
            for key in ("byteStride", "elementStride", "stride")
            if key in metadata
        ):
            raise _directx_setup_error(
                f"DirectX raw buffer {binding.name!r} cannot have a structured stride.",
                "raw-buffer-stride-invalid",
                resource=binding.name,
                type=resource.type_name,
            )
        if payload_size % 4:
            raise _directx_setup_error(
                f"DirectX raw buffer {binding.name!r} must contain complete 32-bit words.",
                "raw-buffer-view-misaligned",
                resource=binding.name,
                byteLength=payload_size,
                elementSizeBytes=4,
            )
        return 0
    if namespace != "cbv" and (
        "byteaddressbuffer" in normalized_type
        or ("buffer<" in normalized_type and "structuredbuffer<" not in normalized_type)
    ):
        raise _directx_setup_error(
            f"DirectX buffer view is not supported for {binding.name!r}.",
            "unsupported-buffer-view",
            resource=binding.name,
            type=resource.type_name,
        )
    explicit_stride = next(
        (
            metadata[key]
            for key in ("byteStride", "elementStride", "stride")
            if key in metadata
        ),
        None,
    )
    if explicit_stride is not None:
        stride = _directx_int_field(
            explicit_stride,
            field_name="byteStride",
            resource=binding.name,
        )
    else:
        if "structuredbuffer" in normalized_type:
            match = re.search(r"structuredbuffer<([^>]+)>", normalized_type)
            element_type = match.group(1) if match else ""
            stride = _directx_hlsl_element_stride(element_type)
            if stride is None:
                raise _directx_setup_error(
                    f"DirectX runtime cannot infer the stride for {binding.name!r}.",
                    "buffer-stride-missing",
                    resource=binding.name,
                    type=resource.type_name,
                )
        elif type_name:
            raise _directx_setup_error(
                f"DirectX runtime cannot infer the buffer view for {binding.name!r}.",
                "unsupported-buffer-view",
                resource=binding.name,
                type=resource.type_name,
            )
        else:
            stride = _dtype_size(dtype)
    if (
        stride < 0
        or (stride == 0 and namespace != "cbv")
        or (stride and payload_size % stride)
    ):
        raise _directx_setup_error(
            f"DirectX runtime buffer {binding.name!r} has an invalid byte stride.",
            "buffer-stride-invalid",
            resource=binding.name,
            byteStride=stride,
            byteLength=payload_size,
        )
    return stride


def _directx_hlsl_element_stride(type_name: str) -> int | None:
    scalar_sizes = {
        "float16_t": 2,
        "int16_t": 2,
        "uint16_t": 2,
        "float": 4,
        "float32_t": 4,
        "int": 4,
        "int32_t": 4,
        "uint": 4,
        "uint32_t": 4,
        "int64_t": 8,
        "uint64_t": 8,
    }
    if type_name in scalar_sizes:
        return scalar_sizes[type_name]
    match = re.fullmatch(
        r"(float16_t|int16_t|uint16_t|float|int|uint)([1-4])", type_name
    )
    if match:
        return scalar_sizes[match.group(1)] * int(match.group(2))
    return None


def _directx_constant_metadata(binding: Any) -> dict[str, Any]:
    metadata = {
        **dict(binding.constant.metadata),
        **dict(binding.metadata),
    }
    nested = metadata.get("directx")
    if isinstance(nested, Mapping):
        metadata.update(nested)
    directx_binding = metadata.get("directxBinding")
    if isinstance(directx_binding, Mapping):
        metadata.update(directx_binding)
    elif isinstance(directx_binding, str) and "mechanism" not in metadata:
        metadata["mechanism"] = directx_binding
    if "kind" in metadata and "mechanism" not in metadata:
        metadata["mechanism"] = metadata["kind"]
    if "registerSpace" in metadata and "space" not in metadata:
        metadata["space"] = metadata["registerSpace"]
    return metadata


def _validate_directx_compiled_constant(name: str, binding: Any) -> None:
    reflected_value = binding.constant.value
    if reflected_value is None:
        reflected_value = binding.constant.default
    if reflected_value is None or binding.value != reflected_value:
        raise _directx_setup_error(
            f"DirectX compiled constant {name!r} cannot be overridden at dispatch.",
            "compiled-constant-mismatch",
            constant=name,
            reflectedValue=reflected_value,
            boundValue=binding.value,
        )


def _normalize_directx_dtype(dtype: str | None, *, resource: str) -> str:
    try:
        return _normalize_dtype(dtype, target="DirectX")
    except RuntimeExecutorUnavailable as exc:
        raise _directx_setup_error(
            str(exc),
            "unsupported-dtype",
            resource=resource,
            dtype=dtype,
        ) from exc


def _directx_int_field(
    value: Any,
    *,
    field_name: str,
    resource: str,
    default: int | None = None,
    register_prefix: str | None = None,
) -> int:
    if value is None:
        if default is not None:
            return default
        raise _directx_setup_error(
            f"DirectX runtime {field_name} is required for {resource!r}.",
            "integer-field-missing",
            resource=resource,
            field=field_name,
        )
    normalized = value
    if isinstance(value, str) and register_prefix:
        stripped = value.strip().lower()
        if stripped.startswith(register_prefix):
            normalized = stripped[len(register_prefix) :]
    try:
        result = int(normalized)
    except (TypeError, ValueError) as exc:
        raise _directx_setup_error(
            f"DirectX runtime {field_name} must be an integer for {resource!r}.",
            "integer-field-invalid",
            resource=resource,
            field=field_name,
            value=value,
        ) from exc
    if result < 0:
        raise _directx_setup_error(
            f"DirectX runtime {field_name} cannot be negative for {resource!r}.",
            "integer-field-invalid",
            resource=resource,
            field=field_name,
            value=result,
        )
    return result


def _directx_setup_error(
    message: str,
    reason_kind: str,
    **details: Any,
) -> RuntimeAdapterSetupError:
    return RuntimeAdapterSetupError(
        message,
        details={
            "target": "directx",
            "runtime": DirectXComputeRuntime.name,
            "reasonKind": reason_kind,
            **details,
        },
    )


def _align_to(value: int, alignment: int) -> int:
    value = max(value, 1)
    return max(alignment, ((value + alignment - 1) // alignment) * alignment)


_OPENGL_SPECIALIZATION_KINDS = frozenset(
    ("specialization-constant", "function-constant")
)
_OPENGL_SPECIALIZATION_TYPE_ALIASES = {
    "bool": "bool",
    "boolean": "bool",
    "int": "int32",
    "i32": "int32",
    "int32": "int32",
    "int32_t": "int32",
    "uint": "uint32",
    "u32": "uint32",
    "uint32": "uint32",
    "uint32_t": "uint32",
    "float": "float32",
    "f32": "float32",
    "float32": "float32",
    "float32_t": "float32",
}


def _opengl_constant_is_specialization(binding: Any) -> bool:
    kind = str(binding.constant.kind or "").strip().lower().replace("_", "-")
    return kind in _OPENGL_SPECIALIZATION_KINDS


def _opengl_request_requires_specialization(request: RuntimeExecutionRequest) -> bool:
    return any(
        str(constant.kind or "").strip().lower().replace("_", "-")
        in _OPENGL_SPECIALIZATION_KINDS
        for constant in request.adapter_contract.specialization_constants
    )


def _opengl_request_requires_spirv(request: RuntimeExecutionRequest) -> bool:
    return _runtime_artifact_format(
        request.artifact
    ) == "SPIR-V binary" or _opengl_request_requires_specialization(request)


def _opengl_dispatch_requires_spirv(
    request: NativeRuntimeDispatchRequest,
    specialization_bindings: Mapping[str, Any],
) -> bool:
    return _runtime_artifact_format(request.artifact) == "SPIR-V binary" or bool(
        specialization_bindings
    )


def _opengl_state_artifact_format(state: Any) -> str | None:
    request = getattr(state, "request", None)
    artifact = getattr(request, "artifact", None)
    return _runtime_artifact_format(artifact)


def _runtime_artifact_format(artifact: Any) -> str | None:
    if not isinstance(artifact, Mapping):
        return None
    for field in ("artifactFormat", "format"):
        artifact_format = artifact.get(field)
        if isinstance(artifact_format, str) and artifact_format.strip():
            return artifact_format.strip()
    return None


def _partition_opengl_constants(
    bindings: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    specializations: dict[str, Any] = {}
    uniforms: dict[str, Any] = {}
    for name, binding in bindings.items():
        target = (
            specializations if _opengl_constant_is_specialization(binding) else uniforms
        )
        target[name] = binding
    return specializations, uniforms


def _prepare_opengl_specializations(
    bindings: Mapping[str, Any],
) -> tuple[_PreparedOpenGLSpecialization, ...]:
    prepared: list[_PreparedOpenGLSpecialization] = []
    seen_ids: dict[int, str] = {}
    for name, binding in bindings.items():
        constant_id = binding.constant.constant_id
        if not isinstance(constant_id, int) or isinstance(constant_id, bool):
            raise _opengl_setup_error(
                f"OpenGL specialization constant {name!r} requires a numeric id.",
                "specialization-id-invalid",
                constant=name,
                constantId=constant_id,
            )
        if constant_id < 0 or constant_id > 0xFFFFFFFF:
            raise _opengl_setup_error(
                f"OpenGL specialization constant {name!r} id is outside uint32 range.",
                "specialization-id-out-of-range",
                constant=name,
                constantId=constant_id,
            )
        previous = seen_ids.get(constant_id)
        if previous is not None:
            raise _opengl_setup_error(
                f"OpenGL specialization constant id {constant_id} is duplicated by "
                f"{previous!r} and {name!r}.",
                "specialization-id-duplicate",
                constantId=constant_id,
                constants=[previous, name],
            )
        seen_ids[constant_id] = name

        if binding.value is None:
            if binding.constant.required:
                raise _opengl_setup_error(
                    f"OpenGL specialization constant {name!r} has no bound value.",
                    "specialization-value-missing",
                    constant=name,
                    constantId=constant_id,
                    dtype=binding.constant.dtype,
                )
            continue
        dtype = _normalize_opengl_specialization_dtype(name, binding.constant.dtype)
        value, encoded_word = _encode_opengl_specialization_value(
            name,
            constant_id,
            dtype,
            binding.value,
        )
        provenance = dict(binding.constant.value_provenance)
        if binding.source is not None:
            provenance.setdefault("bindingSource", binding.source)
        prepared.append(
            _PreparedOpenGLSpecialization(
                name=name,
                constant_id=constant_id,
                dtype=dtype,
                value=value,
                encoded_word=encoded_word,
                source=binding.source,
                value_provenance=provenance,
            )
        )
    return tuple(sorted(prepared, key=lambda item: (item.constant_id, item.name)))


def _normalize_opengl_specialization_dtype(name: str, dtype: Any) -> str:
    normalized = re.sub(r"\s+", "", str(dtype or "")).lower()
    resolved = _OPENGL_SPECIALIZATION_TYPE_ALIASES.get(normalized)
    if resolved is not None:
        return resolved
    if re.search(r"(?:8|16|64)|double|half", normalized):
        reason_kind = "specialization-width-unsupported"
        message = (
            f"OpenGL specialization constant {name!r} uses unsupported scalar "
            f"width {dtype!r}; only bool and 32-bit scalar values are supported."
        )
    else:
        reason_kind = "specialization-type-unsupported"
        message = (
            f"OpenGL specialization constant {name!r} requires a bool, int32, "
            f"uint32, or float32 scalar type, not {dtype!r}."
        )
    raise _opengl_setup_error(
        message,
        reason_kind,
        constant=name,
        dtype=dtype,
        supportedTypes=["bool", "int32", "uint32", "float32"],
    )


def _encode_opengl_specialization_value(
    name: str,
    constant_id: int,
    dtype: str,
    value: Any,
) -> tuple[Any, int]:
    details = {
        "constant": name,
        "constantId": constant_id,
        "dtype": dtype,
        "valueType": type(value).__name__,
    }
    if isinstance(value, (str, int, float, bool)) or value is None:
        details["value"] = value
    if dtype == "bool":
        if not isinstance(value, bool):
            raise _opengl_setup_error(
                f"OpenGL bool specialization constant {name!r} requires a bool value.",
                "specialization-value-type-invalid",
                **details,
            )
        return value, int(value)
    if dtype in {"int32", "uint32"}:
        if not isinstance(value, int) or isinstance(value, bool):
            raise _opengl_setup_error(
                f"OpenGL {dtype} specialization constant {name!r} requires an integer value.",
                "specialization-value-type-invalid",
                **details,
            )
        minimum, maximum = (
            (-0x80000000, 0x7FFFFFFF) if dtype == "int32" else (0, 0xFFFFFFFF)
        )
        if value < minimum or value > maximum:
            raise _opengl_setup_error(
                f"OpenGL {dtype} specialization constant {name!r} is out of range.",
                "specialization-value-out-of-range",
                minimum=minimum,
                maximum=maximum,
                **details,
            )
        if dtype == "int32":
            encoded = struct.unpack("<I", struct.pack("<i", value))[0]
        else:
            encoded = value
        return value, encoded
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise _opengl_setup_error(
            f"OpenGL float32 specialization constant {name!r} requires a numeric value.",
            "specialization-value-type-invalid",
            **details,
        )
    try:
        normalized_value = float(value)
    except (OverflowError, ValueError) as exc:
        raise _opengl_setup_error(
            f"OpenGL float32 specialization constant {name!r} is out of range.",
            "specialization-value-out-of-range",
            **details,
        ) from exc
    if not math.isfinite(normalized_value):
        raise _opengl_setup_error(
            f"OpenGL float32 specialization constant {name!r} must be finite.",
            "specialization-value-invalid",
            **details,
        )
    try:
        encoded = struct.unpack("<I", struct.pack("<f", normalized_value))[0]
    except (OverflowError, struct.error) as exc:
        raise _opengl_setup_error(
            f"OpenGL float32 specialization constant {name!r} is out of range.",
            "specialization-value-out-of-range",
            **details,
        ) from exc
    return normalized_value, encoded


def _prepare_opengl_uniform_values(name: str, binding: Any) -> tuple[list[Any], str]:
    values = _flatten_values(binding.value)
    if not 1 <= len(values) <= 4:
        raise _opengl_setup_error(
            f"OpenGL runtime uniform {name!r} requires one to four scalar values.",
            "uniform-value-shape-unsupported",
            constant=name,
            valueCount=len(values),
        )
    normalized = re.sub(r"\s+", "", str(binding.constant.dtype or "")).lower()
    dtype = _OPENGL_SPECIALIZATION_TYPE_ALIASES.get(normalized)
    if dtype is None:
        raise _opengl_setup_error(
            f"OpenGL runtime uniform {name!r} has unsupported dtype "
            f"{binding.constant.dtype!r}.",
            "uniform-type-unsupported",
            constant=name,
            dtype=binding.constant.dtype,
        )
    if dtype == "bool":
        if any(not isinstance(value, bool) for value in values):
            raise _opengl_setup_error(
                f"OpenGL bool uniform {name!r} requires bool values.",
                "uniform-value-type-invalid",
                constant=name,
                dtype=dtype,
            )
        return [int(value) for value in values], "i"
    if dtype in {"int32", "uint32"}:
        if any(
            not isinstance(value, int) or isinstance(value, bool) for value in values
        ):
            raise _opengl_setup_error(
                f"OpenGL {dtype} uniform {name!r} requires integer values.",
                "uniform-value-type-invalid",
                constant=name,
                dtype=dtype,
            )
        minimum, maximum = (
            (-0x80000000, 0x7FFFFFFF) if dtype == "int32" else (0, 0xFFFFFFFF)
        )
        if any(value < minimum or value > maximum for value in values):
            raise _opengl_setup_error(
                f"OpenGL {dtype} uniform {name!r} is out of range.",
                "uniform-value-out-of-range",
                constant=name,
                dtype=dtype,
                minimum=minimum,
                maximum=maximum,
            )
        return values, "i" if dtype == "int32" else "ui"
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        for value in values
    ):
        raise _opengl_setup_error(
            f"OpenGL float32 uniform {name!r} requires finite numeric values.",
            "uniform-value-type-invalid",
            constant=name,
            dtype=dtype,
        )
    return [float(value) for value in values], "f"


def _opengl_entry_point_available(function: Any) -> bool:
    if not callable(function):
        return False
    try:
        return bool(function)
    except Exception:
        return False


def _read_opengl_version(gl: Any) -> None:
    """Resolve glGetString before the first extension lookup of a process.

    PyOpenGL 4.0.0 reads the extension list with glGetString. When that call is
    also the one that resolves the function, it reads no list, and PyOpenGL
    keeps every extension it was asked about as missing for the context.
    """
    query = getattr(gl, "glGetString", None)
    if not callable(query):
        return
    try:
        query(getattr(gl, "GL_VERSION", _OPENGL_VERSION))
    except Exception:
        # The entry points are checked next and report what is missing.
        return


def _opengl_context_version_code(context: Any) -> int:
    try:
        return int(getattr(context, "version_code", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _opengl_subgroup_width_value(value: Any, *, source: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _opengl_setup_error(
            "OpenGL exact subgroup width must be a positive integer.",
            "subgroup-width-contract-invalid",
            contractSource=source,
            subgroupWidth=value,
        )
    if value > 128 or value & (value - 1):
        raise _opengl_setup_error(
            "OpenGL exact subgroup width must be a power of two no greater than 128.",
            "subgroup-width-contract-invalid",
            contractSource=source,
            subgroupWidth=value,
        )
    return value


def _opengl_execution_config_subgroup_width(
    execution_config: Mapping[str, Any],
    *,
    source: str,
) -> int | None:
    values = []
    for field_name in ("subgroupWidth", "subgroup_width", "waveSize", "wave_size"):
        if field_name not in execution_config:
            continue
        value = _opengl_subgroup_width_value(
            execution_config[field_name],
            source=f"{source}.{field_name}",
        )
        if value is not None:
            values.append(value)
    if len(set(values)) > 1:
        raise _opengl_setup_error(
            "OpenGL execution metadata declares conflicting subgroup widths.",
            "subgroup-width-contract-conflict",
            contractSource=source,
            subgroupWidths=sorted(set(values)),
        )
    return values[0] if values else None


def _opengl_shader_subgroup_width(shader_artifact: str | bytes) -> int | None:
    if not isinstance(shader_artifact, str):
        return None
    matches = list(_OPENGL_REQUIRED_SUBGROUP_WIDTH_RE.finditer(shader_artifact))
    if not matches:
        return None
    if len(matches) != 1:
        raise _opengl_setup_error(
            "OpenGL artifact declares multiple exact subgroup-width markers.",
            "subgroup-width-marker-ambiguous",
            marker="CROSSTL_REQUIRED_SUBGROUP_WIDTH",
            markerCount=len(matches),
        )
    token = matches[0].group("width")
    match = re.fullmatch(r"(?P<value>(?:0[xX][0-9A-Fa-f]+)|(?:[0-9]+))[uU]?", token)
    if match is None:
        raise _opengl_setup_error(
            "OpenGL artifact subgroup-width marker is not an integer literal.",
            "subgroup-width-marker-invalid",
            marker="CROSSTL_REQUIRED_SUBGROUP_WIDTH",
            markerValue=token,
        )
    return _opengl_subgroup_width_value(
        int(match.group("value"), 0),
        source="artifact.CROSSTL_REQUIRED_SUBGROUP_WIDTH",
    )


def _opengl_dispatch_required_subgroup_width(
    request: NativeRuntimeDispatchRequest,
    shader_artifact: str | bytes,
) -> int | None:
    metadata_width = _opengl_execution_config_subgroup_width(
        request.execution_config,
        source="dispatch.executionConfig",
    )
    marker_width = _opengl_shader_subgroup_width(shader_artifact)
    if (
        metadata_width is not None
        and marker_width is not None
        and metadata_width != marker_width
    ):
        raise _opengl_setup_error(
            "OpenGL artifact and execution metadata require different subgroup widths.",
            "subgroup-width-contract-conflict",
            executionSubgroupWidth=metadata_width,
            artifactSubgroupWidth=marker_width,
        )
    return metadata_width if metadata_width is not None else marker_width


def _opengl_runtime_request_required_subgroup_width(
    request: RuntimeExecutionRequest,
) -> int | None:
    selected_entry = request.fixture.entry_point
    widths = []
    for entry_point in request.adapter_contract.entry_points:
        if selected_entry is not None and entry_point.name != selected_entry:
            continue
        width = _opengl_execution_config_subgroup_width(
            entry_point.execution_config,
            source=f"runtimeAdapter.entryPoints.{entry_point.name}.executionConfig",
        )
        if width is not None:
            widths.append(width)
    if len(set(widths)) > 1:
        raise _opengl_setup_error(
            "OpenGL runtime request selects conflicting subgroup widths.",
            "subgroup-width-contract-conflict",
            subgroupWidths=sorted(set(widths)),
        )
    return widths[0] if widths else None


def _opengl_status(value: Any) -> bool:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        value = value[0] if value else 0
    try:
        return bool(int(value))
    except (TypeError, ValueError):
        return bool(value)


def _opengl_info_log(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    text = str(value or "").strip()
    return text or "no driver log was provided"


def _opengl_setup_error(
    message: str,
    reason_kind: str,
    **details: Any,
) -> RuntimeAdapterSetupError:
    return RuntimeAdapterSetupError(
        message,
        details={
            "target": "opengl",
            "runtime": OpenGLComputeRuntime.name,
            "reasonKind": reason_kind,
            **details,
        },
    )


def _release_opengl_object(value: Any) -> None:
    if value is None:
        return
    release = getattr(value, "release", None)
    if callable(release):
        try:
            release()
        except Exception:
            pass


def _vulkan_descriptor_type(vk: Any, resource_kind: str | None) -> Any:
    if resource_kind in {"constant-buffer", "uniform"}:
        return vk.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
    return vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER


def _vulkan_buffer_usage(vk: Any, resource_kind: str | None) -> Any:
    if resource_kind in {"constant-buffer", "uniform"}:
        return vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
    return vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT


def _prepare_vulkan_buffers(
    bindings: Mapping[str, NativeRuntimeBufferBinding],
) -> tuple[_PreparedVulkanBuffer, ...]:
    prepared = []
    seen_bindings: set[tuple[int, int]] = set()
    for name, binding in bindings.items():
        if binding.observe_input:
            raise RuntimeAdapterSetupError(
                "Vulkan input observations are not implemented.",
                details={
                    "reasonKind": "input-observation-unsupported",
                    "resource": name,
                },
            )
        resource = binding.binding
        readback = _binding_requires_readback(binding)
        if resource.kind not in (
            None,
            "buffer",
            "storage-buffer",
            "constant-buffer",
            "uniform",
        ):
            raise RuntimeExecutorUnavailable(
                f"Vulkan compute runtime supports buffer resources only: {name}."
            )
        if resource.binding is None:
            raise RuntimeExecutorUnavailable(
                f"Vulkan compute runtime requires an explicit binding for {name}."
            )
        set_index = _int_field(resource.set, default=0)
        binding_index = _int_field(resource.binding)
        descriptor = (set_index, binding_index)
        if descriptor in seen_bindings:
            raise RuntimeExecutorUnavailable(
                "Vulkan compute runtime requires unique set/binding pairs."
            )
        seen_bindings.add(descriptor)
        dtype = _normalize_dtype(binding.dtype, target="Vulkan")
        readback_encoding = _buffer_readback_encoding(binding, dtype)
        shape = tuple(int(value) for value in binding.shape)
        element_count = _native_buffer_element_count(binding)
        if binding.value is None and readback:
            payload = b"\x00" * (element_count * _dtype_size(dtype))
        else:
            payload = _native_buffer_payload(
                binding,
                dtype,
                expected_count=element_count,
                target="Vulkan",
            )
        prepared.append(
            _PreparedVulkanBuffer(
                name=name,
                set_index=set_index,
                binding_index=binding_index,
                resource_kind=resource.kind,
                dtype=dtype,
                shape=shape,
                source=binding.source,
                readback=readback,
                output_name=_runtime_value_name(binding),
                payload=payload,
                readback_encoding=readback_encoding,
            )
        )
    return tuple(
        sorted(prepared, key=lambda item: (item.set_index, item.binding_index))
    )


def _prepare_opengl_buffers(
    bindings: Mapping[str, NativeRuntimeBufferBinding],
) -> tuple[_PreparedOpenGLBuffer, ...]:
    prepared = []
    seen_bindings: set[tuple[str, int]] = set()
    for name, binding in bindings.items():
        _validate_input_observation_binding(binding)
        resource = binding.binding
        readback = _binding_requires_readback(binding)
        if resource.kind not in (
            None,
            "buffer",
            "storage-buffer",
            "constant-buffer",
            "uniform",
        ):
            raise RuntimeExecutorUnavailable(
                f"OpenGL compute runtime supports buffer resources only: {name}."
            )
        if resource.binding is None:
            raise RuntimeExecutorUnavailable(
                f"OpenGL compute runtime requires an explicit binding for {name}."
            )
        set_index = _int_field(resource.set, default=0)
        if set_index != 0:
            raise RuntimeExecutorUnavailable(
                "OpenGL compute runtime does not support nonzero descriptor sets."
            )
        binding_index = _int_field(resource.binding)
        namespace = (
            "uniform" if resource.kind in {"constant-buffer", "uniform"} else "storage"
        )
        if readback and namespace == "uniform":
            raise _opengl_setup_error(
                f"OpenGL uniform buffer {name!r} cannot be a runtime output resource.",
                "unsupported-output-resource",
                resource=name,
                resourceKind=resource.kind,
                binding=binding_index,
            )
        access = str(resource.access or "").strip().lower().replace("-", "_")
        if readback and access in {
            "read",
            "read_only",
            "readonly",
        }:
            raise _opengl_setup_error(
                f"OpenGL output resource {name!r} is reflected as read-only.",
                "resource-access-mismatch",
                resource=name,
                resourceKind=resource.kind,
                access=resource.access,
                binding=binding_index,
            )
        descriptor = (namespace, binding_index)
        if descriptor in seen_bindings:
            raise RuntimeExecutorUnavailable(
                f"OpenGL compute runtime requires unique {namespace} buffer bindings."
            )
        seen_bindings.add(descriptor)
        dtype = _normalize_dtype(binding.dtype, target="OpenGL")
        readback_encoding = _buffer_readback_encoding(binding, dtype)
        shape = tuple(int(value) for value in binding.shape)
        element_count = _native_buffer_element_count(binding)
        payload_size = element_count * _dtype_size(dtype)
        if binding.value is None:
            payload = b""
        else:
            payload = _native_buffer_payload(
                binding,
                dtype,
                expected_count=element_count,
                target="OpenGL",
            )
        (
            allocation_id,
            byte_offset,
            byte_length,
            allocation_size,
        ) = _native_buffer_allocation_view(
            binding,
            payload_size=payload_size,
            target="opengl",
            alignment=_native_storage_record_alignment(
                binding, target="opengl", dtype=dtype, payload_size=payload_size
            )
            or _dtype_size(dtype),
            allow_padding=namespace == "uniform",
        )
        if namespace == "uniform":
            block_size = _scalar_block_size(
                binding, target="opengl", dtype=dtype, payload_size=payload_size
            )
            if (
                binding.allocation is not None
                and binding.allocation.byte_length is not None
                and byte_length < block_size
            ):
                raise _opengl_setup_error(
                    "OpenGL uniform allocation view is smaller than its reflected block.",
                    "allocation-view-payload-mismatch",
                    resource=name,
                    allocationId=allocation_id,
                    byteOffset=byte_offset,
                    byteLength=byte_length,
                    blockSizeBytes=block_size,
                    coordinates={
                        "set": resource.set,
                        "binding": resource.binding,
                        "index": resource.index,
                    },
                )
            if binding.allocation is None or binding.allocation.byte_length is None:
                byte_length = max(byte_length, block_size)
            allocation_size = max(
                allocation_size, byte_offset + max(byte_length, block_size)
            )
        prepared.append(
            _PreparedOpenGLBuffer(
                name=name,
                binding_index=binding_index,
                resource_kind=resource.kind,
                dtype=dtype,
                shape=shape,
                source=binding.source,
                readback=readback,
                output_name=_runtime_value_name(binding),
                payload=payload,
                allocation_size=allocation_size,
                allocation_id=allocation_id,
                byte_offset=byte_offset,
                byte_length=byte_length,
                upload=binding.value is not None,
                writable=access in {"write", "read_write", "readwrite"},
                allocation_explicit=binding.allocation is not None,
                readback_encoding=readback_encoding,
                observe_input=binding.observe_input,
            )
        )
    return tuple(
        sorted(
            prepared,
            key=lambda item: (
                item.resource_kind in {"constant-buffer", "uniform"},
                item.binding_index,
            ),
        )
    )


def _native_storage_record_alignment(
    binding: NativeRuntimeBufferBinding,
    *,
    target: str,
    dtype: str,
    payload_size: int,
    stride: int | None = None,
) -> int | None:
    layout = binding.binding.metadata.get("scalarLayout")
    if not isinstance(layout, Mapping) or "structMembers" not in layout:
        return None
    if "payloadEncoding" not in layout and layout.get("elementType") != "record":
        return None
    try:
        expected_stride = validate_storage_record_layout(layout)
        if (
            binding.binding.kind not in {"buffer", "storage-buffer"}
            or layout["storageLayout"]
            != {"directx": "hlsl-structured-buffer", "opengl": "std430"}[target]
            or dtype != "uint32"
            or binding.encoding is not None
            or payload_size <= 0
            or payload_size % expected_stride
            or (stride is not None and stride != expected_stride)
        ):
            raise ValueError(
                "Mixed storage payload or view does not match its reflected record layout."
            )
    except ValueError as exc:
        raise _scalar_block_error(
            target, str(exc), "storage-record-layout-invalid", resource=binding.name
        ) from exc
    return layout["alignmentBytes"]


def _scalar_block_size(
    binding: NativeRuntimeBufferBinding,
    *,
    target: str,
    dtype: str,
    payload_size: int,
) -> int:
    resource = binding.binding
    target_name = {"directx": "DirectX", "opengl": "OpenGL"}[target]
    raw_layout = resource.metadata.get("scalarLayout")
    if raw_layout is None:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has no physical layout metadata.",
            "scalar-block-layout-missing",
            resource=binding.name,
        )
    if not isinstance(raw_layout, Mapping):
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has malformed physical layout metadata.",
            "scalar-block-layout-invalid",
            resource=binding.name,
            scalarLayout=raw_layout,
        )

    if "blockMembers" in raw_layout or "payloadEncoding" in raw_layout:
        try:
            block_size = validate_uniform_block_layout(raw_layout)
        except ValueError as exc:
            raise _scalar_block_error(
                target, str(exc), "uniform-block-layout-invalid", resource=binding.name
            ) from exc
        if (
            raw_layout["storageLayout"] != UNIFORM_BLOCK_STORAGE_LAYOUTS[target]
            or dtype != "uint32"
            or payload_size != block_size
        ):
            raise _scalar_block_error(
                target,
                "Aggregate uniforms require the complete reflected block as uint32 words, including padding.",
                "uniform-block-payload-mismatch",
                resource=binding.name,
                dtype=dtype,
                payloadSizeBytes=payload_size,
                blockSizeBytes=block_size,
            )
        return block_size

    required_fields = {
        "physicalType",
        "elementType",
        "elementSizeBytes",
        "elementStrideBytes",
        "storageLayout",
        "alignmentBytes",
        "blockSizeBytes",
        "memberOffsetBytes",
        "runtimeSized",
    }
    missing_fields = sorted(required_fields.difference(raw_layout))
    if missing_fields:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has incomplete physical layout metadata.",
            "scalar-block-layout-invalid",
            resource=binding.name,
            missingFields=missing_fields,
        )

    storage_layout = raw_layout["storageLayout"]
    expected_storage_layout = {
        "directx": "hlsl-constant-buffer",
        "opengl": "std140",
    }[target]
    if storage_layout != expected_storage_layout:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has an incompatible storage layout.",
            "scalar-block-storage-layout-unsupported",
            resource=binding.name,
            storageLayout=storage_layout,
            expectedStorageLayout=expected_storage_layout,
        )

    integer_fields = {}
    for field_name in (
        "elementSizeBytes",
        "elementStrideBytes",
        "alignmentBytes",
        "blockSizeBytes",
        "memberOffsetBytes",
    ):
        value = raw_layout[field_name]
        if not isinstance(value, int) or isinstance(value, bool):
            raise _scalar_block_error(
                target,
                f"{target_name} scalar block {binding.name!r} has a non-integer {field_name}.",
                "scalar-block-layout-invalid",
                resource=binding.name,
                field=field_name,
                value=value,
            )
        integer_fields[field_name] = value

    element_type = str(raw_layout["elementType"] or "").strip().lower()
    physical_type = str(raw_layout["physicalType"] or "").strip().lower()
    vector_width = raw_layout.get("vectorWidth", 1)
    if (
        not isinstance(vector_width, int)
        or isinstance(vector_width, bool)
        or vector_width < 1
        or vector_width > 4
    ):
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has an invalid vector width.",
            "scalar-block-layout-invalid",
            resource=binding.name,
            vectorWidth=vector_width,
        )
    try:
        storage_dtype = encoded_storage_dtype(
            raw_layout,
            target=target,
            resource_kind="constant-buffer",
            logical_dtype=dtype,
        )
    except ValueError as exc:
        raise _scalar_block_error(
            target,
            str(exc),
            "scalar-block-storage-encoding-invalid",
            resource=binding.name,
        ) from exc
    expected_physical_type = {
        "float16": "float16_t",
        "int16": "int16_t",
        "uint16": "uint16_t",
        "float32": "float",
        "int32": "int",
        "uint32": "uint",
        "int64": "int64_t",
        "uint64": "uint64_t",
    }[storage_dtype]
    if vector_width != 1:
        expected_physical_type = f"{expected_physical_type}{vector_width}"
    expected_element_size = _dtype_size(dtype) * vector_width
    element_size = integer_fields["elementSizeBytes"]
    element_stride = integer_fields["elementStrideBytes"]
    if (
        element_type != storage_dtype
        or physical_type != expected_physical_type
        or element_size != expected_element_size
        or element_stride != element_size
        or payload_size != element_size
    ):
        raise _scalar_block_error(
            target,
            f"{target_name} constant and uniform buffers support one reflected scalar or vector value.",
            "scalar-block-element-layout-unsupported",
            resource=binding.name,
            dtype=dtype,
            payloadSizeBytes=payload_size,
            vectorWidth=vector_width,
            elementType=raw_layout["elementType"],
            physicalType=raw_layout["physicalType"],
            expectedPhysicalType=expected_physical_type,
            elementSizeBytes=element_size,
            elementStrideBytes=element_stride,
        )

    member_offset = integer_fields["memberOffsetBytes"]
    if member_offset != 0:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} requires member offset zero.",
            "scalar-block-member-offset-unsupported",
            resource=binding.name,
            memberOffsetBytes=member_offset,
        )
    if raw_layout["runtimeSized"] is not False:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} cannot be runtime-sized.",
            "scalar-block-runtime-size-invalid",
            resource=binding.name,
            runtimeSized=raw_layout["runtimeSized"],
        )

    alignment = integer_fields["alignmentBytes"]
    if alignment < 16 or alignment & (alignment - 1):
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has an invalid alignment.",
            "scalar-block-alignment-invalid",
            resource=binding.name,
            alignmentBytes=alignment,
        )
    block_size = integer_fields["blockSizeBytes"]
    if block_size < payload_size or block_size % alignment:
        raise _scalar_block_error(
            target,
            f"{target_name} scalar block {binding.name!r} has an invalid block size.",
            "scalar-block-size-invalid",
            resource=binding.name,
            payloadSizeBytes=payload_size,
            blockSizeBytes=block_size,
            alignmentBytes=alignment,
        )
    return block_size


def _scalar_block_error(
    target: str,
    message: str,
    reason_kind: str,
    **details: Any,
) -> RuntimeAdapterSetupError:
    if target == "directx":
        return _directx_setup_error(message, reason_kind, **details)
    return _opengl_setup_error(message, reason_kind, **details)


def _native_buffer_allocation_view(
    binding: NativeRuntimeBufferBinding,
    *,
    payload_size: int,
    target: str,
    alignment: int,
    allow_padding: bool = False,
) -> tuple[str, int, int, int]:
    view = binding.allocation
    allocation_id = (
        view.allocation_id if view is not None else f"binding:{binding.name}"
    )
    byte_offset = view.byte_offset if view is not None else 0
    byte_length = (
        view.byte_length
        if view is not None and view.byte_length is not None
        else payload_size
    )
    allocation_size = (
        view.allocation_byte_length
        if view is not None and view.allocation_byte_length is not None
        else byte_offset + byte_length
    )

    details = {
        "resource": binding.name,
        "allocationId": allocation_id,
        "byteOffset": byte_offset,
        "byteLength": byte_length,
        "allocationByteLength": allocation_size,
        "coordinates": {
            "set": binding.binding.set,
            "binding": binding.binding.binding,
            "index": binding.binding.index,
        },
    }
    error = _directx_setup_error if target == "directx" else _opengl_setup_error
    target_name = {"directx": "DirectX", "opengl": "OpenGL"}[target]
    if not isinstance(allocation_id, str) or not allocation_id.strip():
        raise error(
            f"{target_name} runtime allocation IDs must be non-empty strings.",
            "allocation-id-invalid",
            **details,
        )
    if (
        any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (byte_offset, byte_length, allocation_size)
        )
        or byte_length == 0
        or allocation_size == 0
    ):
        raise error(
            f"{target_name} runtime allocation ranges must use positive byte lengths.",
            "allocation-range-invalid",
            **details,
        )
    if byte_offset % alignment or byte_length % alignment:
        raise error(
            f"{target_name} runtime allocation view is not element-aligned.",
            "allocation-view-misaligned",
            alignmentBytes=alignment,
            **details,
        )
    if byte_offset + byte_length > allocation_size:
        raise error(
            f"{target_name} runtime allocation view exceeds its allocation.",
            "allocation-view-out-of-bounds",
            **details,
        )
    if payload_size > byte_length or (
        not allow_padding and payload_size != byte_length
    ):
        raise error(
            f"{target_name} runtime payload does not match its allocation view.",
            "allocation-view-payload-mismatch",
            payloadByteLength=payload_size,
            **details,
        )
    return allocation_id.strip(), byte_offset, byte_length, allocation_size


def _runtime_value_name(binding: NativeRuntimeBufferBinding) -> str | None:
    expected_output = binding.expected_output
    expected_output_name = expected_output.name if expected_output is not None else None
    if isinstance(expected_output_name, str) and expected_output_name.strip():
        return expected_output_name.strip()
    value_name = binding.metadata.get("runtimeValueName")
    if isinstance(value_name, str) and value_name.strip():
        return value_name.strip()
    return None


def _binding_requires_readback(binding: NativeRuntimeBufferBinding) -> bool:
    return binding.expected_output is not None or binding.source == "expectedOutput"


def _validate_input_observation_binding(binding: NativeRuntimeBufferBinding) -> None:
    if type(binding.observe_input) is not bool:
        raise RuntimeAdapterSetupError(
            "Input observation selection must be a boolean.",
            details={
                "reasonKind": "input-observation-invalid",
                "resource": binding.name,
            },
        )
    if binding.observe_input and (
        binding.binding.access != "read"
        or binding.value is None
        or _binding_requires_readback(binding)
    ):
        raise RuntimeAdapterSetupError(
            "Input observations require an uploaded read-only resource, not an output.",
            details={
                "reasonKind": "input-observation-access",
                "resource": binding.name,
            },
        )


def _input_observation_readback(
    payload: bytes, view_size: int, input_size: int
) -> dict[str, str]:
    if len(payload) != view_size or not 0 < input_size <= view_size:
        raise RuntimeAdapterDispatchError(
            "Input observation readback does not match its allocation view.",
            details={
                "reasonKind": "input-observation-size-mismatch",
                "expectedByteLength": view_size,
                "actualByteLength": len(payload),
            },
        )
    # Alignment padding is not part of the caller's validated input value.
    return {"observationBytes": payload[:input_size].hex()}


def _buffer_readback_encoding(
    binding: NativeRuntimeBufferBinding, dtype: str
) -> str | None:
    encoding = (
        binding.expected_output.encoding
        if binding.expected_output is not None
        else (binding.encoding if binding.source == "expectedOutput" else None)
    )
    try:
        validate_value_encoding(binding.encoding, dtype)
        if _binding_requires_readback(binding):
            validate_value_encoding(encoding, dtype)
    except ValueError as exc:
        raise RuntimeAdapterSetupError(
            str(exc),
            details={"reasonKind": "value-encoding-invalid", "resource": binding.name},
        ) from exc
    return encoding


def _workgroup_count(
    request: NativeRuntimeDispatchRequest,
    *,
    target: str = "Vulkan",
    node_index: int | None = None,
) -> tuple[int, int, int]:
    dispatch = request.dispatch
    if dispatch is None:
        raise RuntimeExecutorUnavailable(
            f"{target} compute runtime requires dispatch geometry."
        )
    if getattr(dispatch, "thread_grid_size", ()) != ():
        raise RuntimeAdapterSetupError(
            f"{target} runtime does not implement exact thread-grid dispatch.",
            details={
                "target": target.lower(),
                "reasonKind": "exact-thread-grid-unsupported",
                **({"nodeIndex": node_index} if node_index is not None else {}),
            },
        )
    counts = _pad3(
        dispatch.workgroup_count,
        field_name="workgroupCount",
        target=target,
        allow_empty=True,
        node_index=node_index,
    )
    if counts:
        return counts
    global_size = _pad3(
        dispatch.global_size,
        field_name="globalSize",
        target=target,
        allow_empty=True,
        node_index=node_index,
    )
    local_size = _pad3(
        dispatch.workgroup_size,
        field_name="workgroupSize",
        target=target,
        allow_empty=True,
        node_index=node_index,
    )
    if not global_size or not local_size:
        raise RuntimeExecutorUnavailable(
            f"{target} compute runtime requires workgroupCount or "
            "globalSize/workgroupSize."
        )
    return tuple(
        (global_value + local_value - 1) // local_value
        for global_value, local_value in zip(global_size, local_size)
    )


def _pad3(
    values: Sequence[int] | None,
    *,
    field_name: str,
    target: str = "Vulkan",
    allow_empty: bool = False,
    node_index: int | None = None,
) -> tuple[int, ...]:
    sequence = isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, bytearray)
    )
    # RuntimeDispatchGeometry uses an empty tuple for omitted metadata.
    if allow_empty and (values is None or (sequence and len(values) == 0)):
        return ()
    if (
        not sequence
        or not 1 <= len(values) <= 3
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in values
        )
    ):
        details = {
            "target": target.lower(),
            "reasonKind": "dispatch-dimensions-invalid",
            "field": field_name,
            "requested": list(values) if sequence else repr(values),
        }
        if node_index is not None:
            details["nodeIndex"] = node_index
        raise RuntimeAdapterSetupError(
            f"{target} compute runtime {field_name} requires one to three positive integers.",
            details=details,
        )
    padded = tuple(values) + (1,) * (3 - len(values))
    return padded[:3]


def _validate_dispatch_limits(
    counts: Sequence[int],
    size: Sequence[int] | None,
    *,
    target: str,
    max_count: Any,
    max_size: Any,
    max_invocations: Any,
    node_index: int | None = None,
) -> None:
    limits = {
        "maxWorkgroupCount": max_count,
        "maxWorkgroupSize": max_size,
        "maxWorkgroupInvocations": max_invocations,
    }
    for name, value in limits.items():
        values = value if name != "maxWorkgroupInvocations" else (value,)
        expected = 3 if name != "maxWorkgroupInvocations" else 1
        if (
            not isinstance(values, (tuple, list))
            or len(values) != expected
            or any(
                not isinstance(item, int) or isinstance(item, bool) or item <= 0
                for item in values
            )
        ):
            raise RuntimeAdapterSetupError(
                f"{target} compute dispatch limits are unavailable or invalid.",
                details={
                    "target": target,
                    "reasonKind": "dispatch-limits-unavailable",
                    "field": name,
                },
            )
    counts = _pad3(
        counts, field_name="workgroupCount", target=target, node_index=node_index
    )
    size = (
        _pad3(
            size,
            field_name="workgroupSize",
            target=target,
            allow_empty=True,
            node_index=node_index,
        )
        or None
    )
    details = {
        "target": target,
        "reasonKind": "dispatch-limit-exceeded",
        "workgroupCount": list(counts),
        "workgroupSize": list(size) if size else None,
        "limits": {
            name: list(value) if isinstance(value, (list, tuple)) else value
            for name, value in limits.items()
        },
    }
    if node_index is not None:
        details["nodeIndex"] = node_index
    for field, requested, maximum in (
        ("workgroupCount", counts, max_count),
        ("workgroupSize", size, max_size),
    ):
        if requested is None:
            continue
        for axis, (value, limit) in enumerate(zip(requested, maximum)):
            if value > limit:
                raise RuntimeAdapterSetupError(
                    f"{target} {field}[{axis}] exceeds the native dispatch limit.",
                    details={
                        **details,
                        "field": field,
                        "axis": axis,
                        "requested": value,
                        "maximum": limit,
                    },
                )
    if size and math.prod(size) > max_invocations:
        raise RuntimeAdapterSetupError(
            f"{target} workgroup invocation count exceeds the native dispatch limit.",
            details={
                **details,
                "field": "workgroupInvocations",
                "requested": math.prod(size),
                "maximum": max_invocations,
            },
        )


def _check_opengl_error(
    context: Any, *, phase: str, node_index: int | None = None
) -> None:
    details = {"target": "opengl", "phase": phase}
    if node_index is not None:
        details["nodeIndex"] = node_index
    try:
        error = context.error
    except Exception as exc:
        raise RuntimeAdapterDispatchError(
            "OpenGL error state could not be queried.",
            details={
                **details,
                "reasonKind": "opengl-error-query-failed",
                "error": str(exc),
            },
        ) from exc
    if error != "GL_NO_ERROR":
        raise RuntimeAdapterDispatchError(
            f"OpenGL reported {error} during {phase}.",
            details={
                **details,
                "reasonKind": "opengl-api-error",
                "glError": str(error),
            },
        )


def _int_field(value: Any, *, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise RuntimeExecutorUnavailable("Expected an integer field.")
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeExecutorUnavailable(
            f"Expected an integer field, got {value!r}."
        ) from exc


def _normalize_dtype(dtype: str | None, *, target: str = "Vulkan") -> str:
    aliases = {
        "bfloat": "bfloat16",
        "bfloat16_t": "bfloat16",
        "short": "int16",
        "i16": "int16",
        "int16_t": "int16",
        "ushort": "uint16",
        "u16": "uint16",
        "uint16_t": "uint16",
        "half": "float16",
        "f16": "float16",
        "float16_t": "float16",
        "char": "int8",
        "i8": "int8",
        "int8_t": "int8",
        "uchar": "uint8",
        "u8": "uint8",
        "uint8_t": "uint8",
        "boolean": "bool",
        "float": "float32",
        "f32": "float32",
        "float32_t": "float32",
        "uint": "uint32",
        "u32": "uint32",
        "uint32_t": "uint32",
        "int": "int32",
        "i32": "int32",
        "int32_t": "int32",
        "i64": "int64",
        "int64_t": "int64",
        "long": "int64",
        "u64": "uint64",
        "uint64_t": "uint64",
        "ulong": "uint64",
    }
    normalized = str(dtype or "").strip().lower()
    value = aliases.get(normalized, normalized)
    if value in {"float16", "int16", "uint16"} and target.lower() in {
        "metal",
        "directx",
    }:
        return value
    if value in {"bfloat16", "bool", "int8", "uint8"} and target.lower() == "metal":
        return value
    if value not in {"float32", "uint32", "int32", "uint64", "int64"}:
        raise RuntimeExecutorUnavailable(
            f"{target} compute runtime supports float32, uint32, int32, uint64, "
            f"and int64 buffers, not {dtype!r}."
        )
    return value


def _dtype_format(dtype: str) -> str:
    return {
        "bfloat16": "H",
        "int16": "h",
        "uint16": "H",
        "float16": "e",
        "int8": "b",
        "uint8": "B",
        "bool": "?",
        "float32": "f",
        "uint32": "I",
        "int32": "i",
        "uint64": "Q",
        "int64": "q",
    }[dtype]


def _dtype_size(dtype: str) -> int:
    return struct.calcsize("<" + _dtype_format(dtype))


_flatten_values = flatten_values


def _native_buffer_element_count(binding: NativeRuntimeBufferBinding) -> int:
    if binding.shape:
        return math.prod(int(value) for value in binding.shape)
    if binding.upload_snapshot is not None:
        return binding.upload_snapshot.element_count
    return len(_flatten_values(binding.value))


def _snapshot_native_buffer_binding(
    binding: NativeRuntimeBufferBinding, *, target: str
) -> NativeRuntimeBufferBinding:
    if binding.value is None or binding.binding.kind not in {
        None,
        "buffer",
        "storage-buffer",
        "constant-buffer",
        "uniform",
    }:
        return binding
    dtype = _normalize_dtype(binding.dtype, target=target)
    count = _native_buffer_element_count(binding)
    if binding.upload_snapshot is not None:
        _native_buffer_payload(binding, dtype, expected_count=count, target=target)
        return binding
    payload = _pack_values(
        binding.value,
        dtype,
        expected_count=count,
        target=target,
        encoding=binding.encoding,
    )
    return replace(
        binding,
        upload_snapshot=_NativeRuntimeUploadSnapshot(
            dtype=dtype,
            shape=tuple(binding.shape),
            encoding=binding.encoding,
            element_count=count,
            payload=payload,
        ),
    )


def _native_buffer_payload(
    binding: NativeRuntimeBufferBinding,
    dtype: str,
    *,
    expected_count: int,
    target: str,
) -> bytes:
    snapshot = binding.upload_snapshot
    if snapshot is None:
        return _pack_values(
            binding.value,
            dtype,
            expected_count=expected_count,
            target=target,
            encoding=binding.encoding,
        )
    if (
        snapshot.dtype != dtype
        or snapshot.shape != tuple(binding.shape)
        or snapshot.encoding != binding.encoding
        or snapshot.element_count != expected_count
        or type(snapshot.payload) is not bytes
        or len(snapshot.payload) != expected_count * _dtype_size(dtype)
    ):
        raise RuntimeAdapterSetupError(
            "Native buffer upload snapshot does not match its binding.",
            details={
                "target": target,
                "resource": binding.name,
                "reasonKind": "upload-snapshot-mismatch",
            },
        )
    return snapshot.payload


def _pack_values(
    value: Any,
    dtype: str,
    *,
    expected_count: int,
    target: str = "Vulkan",
    encoding: str | None = None,
) -> bytes:
    values, types = flatten_scalars(value)
    try:
        validate_value_encoding(encoding, dtype, values)
    except ValueError as exc:
        raise RuntimeExecutorUnavailable(str(exc)) from exc
    if len(values) != expected_count:
        raise RuntimeExecutorUnavailable(
            f"{target} compute runtime buffer value count does not match shape."
        )
    if encoding is not None:
        # One repeated field keeps struct's cached format small even for
        # uploads of millions of storage words.
        code = "H" if dtype in {"float16", "bfloat16"} else "I"
        return struct.pack(f"<{len(values)}{code}", *values)
    payload = pack_scalars(values, dtype, types=types)
    if payload is not None:
        # Exact scalars that fit pack as the checks and code below would.
        return payload
    if dtype == "bool" and not types <= _BOOL_TYPES:
        raise RuntimeExecutorUnavailable(
            f"{target} boolean buffer values must be true or false."
        )
    if dtype in {"int8", "uint8", "int16", "uint16"}:
        width = _dtype_size(dtype) * 8
        low, high = (
            (-(1 << (width - 1)), (1 << (width - 1)) - 1)
            if dtype.startswith("int")
            else (0, (1 << width) - 1)
        )
        if not types <= _INT_TYPES or (
            values and not (low <= min(values) and max(values) <= high)
        ):
            raise RuntimeExecutorUnavailable(
                f"{target} narrow integer buffer values must be integers in [{low}, {high}]."
            )
    if dtype in {"float16", "float32"}:
        special_bits = (
            {
                "nan": 0x7E00,
                "+infinity": 0x7C00,
                "-infinity": 0xFC00,
            }
            if dtype == "float16"
            else {
                "nan": 0x7FC00000,
                "+infinity": 0x7F800000,
                "-infinity": 0xFF800000,
            }
        )
        payload = bytearray()
        for item in values:
            bits = special_bits.get(item) if isinstance(item, str) else None
            if dtype == "float16" and bits is None:
                try:
                    valid = (
                        isinstance(item, (int, float))
                        and not isinstance(item, bool)
                        and math.isfinite(item)
                    )
                    if valid:
                        struct.pack("<e", item)
                except (OverflowError, ValueError, struct.error):
                    valid = False
                if not valid:
                    raise RuntimeExecutorUnavailable(
                        "Binary16 values must be finite representable numbers or explicit nonfinite tokens."
                    )
            payload.extend(
                struct.pack("<H" if dtype == "float16" else "<I", bits)
                if bits is not None
                else struct.pack("<" + _dtype_format(dtype), item)
            )
        return bytes(payload)
    return struct.pack(f"<{len(values)}{_dtype_format(dtype)}", *values)


def _unpack_values(
    payload: bytes,
    dtype: str,
    *,
    target: str = "Vulkan",
    encoding: str | None = None,
) -> list[Any]:
    try:
        validate_value_encoding(encoding, dtype)
    except ValueError as exc:
        raise RuntimeAdapterDispatchError(
            str(exc),
            details={"target": target.lower(), "reasonKind": "value-encoding-invalid"},
        ) from exc
    size = _dtype_size(dtype)
    if dtype == "bool" and bytes(payload).translate(None, b"\x00\x01"):
        raise RuntimeAdapterDispatchError(
            f"{target} boolean output contains a noncanonical storage byte.",
            details={
                "target": target.lower(),
                "reasonKind": "output-layout-invalid",
                "dtype": dtype,
            },
        )
    if len(payload) % size:
        raise RuntimeAdapterDispatchError(
            f"{target} runtime output byte length is not aligned to the dtype size.",
            details={
                "target": target.lower(),
                "reasonKind": "output-layout-invalid",
                "dtype": dtype,
                "byteLength": len(payload),
            },
        )
    count = len(payload) // size
    if count == 0:
        return []
    code = (
        ("H" if dtype in {"float16", "bfloat16"} else "I")
        if encoding is not None
        else _dtype_format(dtype)
    )
    return list(struct.unpack(f"<{count}{code}", payload))


def _buffer_readback(
    payload: bytes,
    dtype: str,
    shape: Sequence[int],
    *,
    target: str,
    encoding: str | None = None,
) -> dict[str, Any]:
    return {
        "dtype": dtype,
        "shape": list(shape),
        "values": _unpack_values(payload, dtype, target=target, encoding=encoding),
        **({"encoding": encoding} if encoding is not None else {}),
    }
