"""Native execution of CUDA and HIP compute artifacts through the driver libraries of NVIDIA and AMD."""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import cuda_hip_interface as interface
from .cuda_hip_interface import InterfaceError, KernelInterface, Layout, Resource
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

__all__ = ["CudaComputeRuntime", "DriverApi", "HipComputeRuntime"]

_STORAGE_KINDS = frozenset({None, "buffer", "storage-buffer"})
_UNIFORM_KINDS = frozenset({"constant-buffer", "uniform", "push-constant"})
_BLOCK_KINDS = frozenset({"cbuffer"})
_BUFFER_KINDS = frozenset({"buffer", "glsl_buffer_block"})


@dataclass(frozen=True)
class DriverApi:
    """The names of the functions that load and launch a kernel, which CUDA and HIP declare with the same arguments."""

    target: str
    label: str
    libraries: tuple[str, ...]
    windows_libraries: tuple[str, ...]
    prefix: str
    names: dict[str, str]
    vector_alignment: int

    def function(self, name: str) -> str:
        return self.prefix + self.names.get(name, name)


CUDA_API = DriverApi(
    target="cuda",
    label="CUDA",
    libraries=("libcuda.so.1", "libcuda.so"),
    windows_libraries=("nvcuda.dll",),
    prefix="cu",
    names={
        "GetDeviceCount": "DeviceGetCount",
        "Malloc": "MemAlloc_v2",
        "Free": "MemFree_v2",
        "MemcpyHtoD": "MemcpyHtoD_v2",
        "MemcpyDtoH": "MemcpyDtoH_v2",
        "ModuleGetGlobal": "ModuleGetGlobal_v2",
        "ModuleLaunchKernel": "LaunchKernel",
        "Synchronize": "CtxSynchronize",
    },
    vector_alignment=16,
)
HIP_API = DriverApi(
    target="hip",
    label="HIP",
    libraries=("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"),
    windows_libraries=("amdhip64_6.dll", "amdhip64.dll"),
    prefix="hip",
    names={"Synchronize": "DeviceSynchronize"},
    vector_alignment=32,
)

_POINTER = ctypes.c_uint64
_OUT = ctypes.c_void_p
_ARGUMENTS = {
    "Init": (ctypes.c_uint,),
    "GetDeviceCount": (_OUT,),
    "DeviceGet": (_OUT, ctypes.c_int),
    "DeviceGetName": (ctypes.c_char_p, ctypes.c_int, ctypes.c_int),
    "ModuleLoadData": (_OUT, ctypes.c_char_p),
    "ModuleUnload": (ctypes.c_void_p,),
    "ModuleGetFunction": (_OUT, ctypes.c_void_p, ctypes.c_char_p),
    "ModuleGetGlobal": (_OUT, _OUT, ctypes.c_void_p, ctypes.c_char_p),
    "Malloc": (_OUT, ctypes.c_size_t),
    "Free": (_POINTER,),
    "MemcpyHtoD": (_POINTER, ctypes.c_char_p, ctypes.c_size_t),
    "MemcpyDtoH": (ctypes.c_void_p, _POINTER, ctypes.c_size_t),
    "ModuleLaunchKernel": (
        ctypes.c_void_p,
        *(ctypes.c_uint,) * 7,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ),
    "Synchronize": (),
}


class _DriverError(RuntimeError):
    """A driver function that returned an error."""


class _Driver:
    """The driver library of one vendor."""

    def __init__(self, api: DriverApi, library: Any):
        self.api = api
        self.library = library

    def call(self, name: str, *arguments: Any) -> None:
        self.checked(self.api.function(name), _ARGUMENTS[name], arguments)

    def checked(self, symbol: str, types: tuple[Any, ...], arguments) -> None:
        function = getattr(self.library, symbol)
        function.argtypes = types
        function.restype = ctypes.c_int
        status = function(*arguments)
        if status:
            raise _DriverError(f"{symbol} returned {status} ({self.message(status)})")

    def message(self, status: int) -> str:
        if self.api.target == "hip":
            function = self.library.hipGetErrorName
            function.argtypes, function.restype = (ctypes.c_int,), ctypes.c_char_p
            text = function(status)
        else:
            text = ctypes.c_char_p()
            self.library.cuGetErrorName(ctypes.c_int(status), ctypes.byref(text))
            text = text.value
        return text.decode("utf-8", "replace") if text else "unknown error"

    def device_name(self, ordinal: int) -> str:
        """The name of the device, after the check that there is one."""
        self.call("Init", 0)
        count = ctypes.c_int(0)
        self.call("GetDeviceCount", ctypes.byref(count))
        if count.value <= ordinal:
            raise _DriverError(f"no {self.api.label} device {ordinal} was found")
        device = ctypes.c_int(0)
        self.call("DeviceGet", ctypes.byref(device), ordinal)
        name = ctypes.create_string_buffer(256)
        self.call("DeviceGetName", name, len(name), device.value)
        return name.value.decode("utf-8", "replace")

    @contextmanager
    def context(self, ordinal: int):
        """Makes the device current. CUDA needs a context for it, and HIP has one for each device."""
        self.call("Init", 0)
        if self.api.target == "hip":
            self.checked("hipSetDevice", (ctypes.c_int,), (ordinal,))
            yield
            return
        device, context = ctypes.c_int(0), ctypes.c_void_p()
        self.call("DeviceGet", ctypes.byref(device), ordinal)
        self.checked(
            "cuCtxCreate_v2",
            (_OUT, ctypes.c_uint, ctypes.c_int),
            (ctypes.byref(context), 0, device.value),
        )
        try:
            yield
        finally:
            self.library.cuCtxDestroy_v2(context)

    @contextmanager
    def module(self, image: bytes):
        module = ctypes.c_void_p()
        self.call("ModuleLoadData", ctypes.byref(module), image)
        try:
            yield module
        finally:
            self.library[self.api.function("ModuleUnload")](module)

    def allocate(self, size: int) -> int:
        address = _POINTER(0)
        self.call("Malloc", ctypes.byref(address), max(size, 1))
        return address.value

    def write(self, address: int, data: bytes) -> None:
        if data:
            self.call("MemcpyHtoD", address, bytes(data), len(data))

    def read(self, address: int, size: int) -> bytes:
        data = ctypes.create_string_buffer(max(size, 1))
        if size:
            self.call("MemcpyDtoH", data, address, size)
        return data.raw[:size]

    def free(self, address: int) -> None:
        self.call("Free", address)

    def variable(self, module, name: str) -> tuple[int, int]:
        """The address and the size of a global variable of the module."""
        address, size = _POINTER(0), ctypes.c_size_t(0)
        self.call(
            "ModuleGetGlobal",
            ctypes.byref(address),
            ctypes.byref(size),
            module,
            name.encode(),
        )
        return address.value, size.value

    def launch(self, module, name: str, groups, local, arguments: list[bytes]) -> None:
        function = ctypes.c_void_p()
        self.call("ModuleGetFunction", ctypes.byref(function), module, name.encode())
        values = [ctypes.create_string_buffer(value, len(value)) for value in arguments]
        pointers = (ctypes.c_void_p * max(len(values), 1))(
            *(ctypes.addressof(value) for value in values)
        )
        self.call(
            "ModuleLaunchKernel",
            function,
            *groups,
            *local,
            0,
            None,
            pointers if values else None,
            None,
        )
        self.call("Synchronize")


@dataclass
class _Buffer:
    """One bound resource: what the host uploads and reads back, and where the kernel finds it."""

    name: str
    payload: bytes
    dtype: str
    shape: tuple[int, ...]
    encoding: str | None
    output: str | None
    observed: bool
    allocation: Any
    kind: str | None
    parameter: str | None = None
    resource: Resource | None = None

    def readback(self, payload: bytes, label: str):
        if self.observed:
            return _input_observation_readback(
                payload, len(self.payload), len(self.payload)
            )
        return _buffer_readback(
            payload, self.dtype, self.shape, target=label, encoding=self.encoding
        )


@dataclass
class _Memory:
    """The device memory of one dispatch."""

    driver: _Driver
    addresses: list[int] = field(default_factory=list)
    shared: dict[str, tuple[int, bytearray, bytearray]] = field(default_factory=dict)

    def place(self, data: bytes) -> int:
        address = self.driver.allocate(len(data))
        self.addresses.append(address)
        self.driver.write(address, data)
        return address

    def release(self) -> None:
        for address in self.addresses:
            self.driver.free(address)


class _ComputeRuntime:
    """Launches compiled kernels with the buffers, uniform blocks and constants of a runtime fixture.

    A buffer value has the bytes that the source language gives it for a block (std140, std430 or HLSL registers), and
    the ones of the generated declaration for a kernel parameter or a structured buffer.
    """

    api: DriverApi
    name: str
    supports_input_observations = True

    def __init__(self, *, library_loader=None, device: int = 0):
        self._library_loader = library_loader or ctypes.CDLL
        self.device = int(device)
        self._loaded: _Driver | None = None

    @property
    def target(self) -> str:
        return self.api.target

    def is_available(self, adapter, request) -> RuntimeExecutorAvailability:
        _ = adapter, request
        details = {"target": self.target, "runtime": self.name}
        try:
            name = self._driver().device_name(self.device)
        except RuntimeExecutorUnavailable as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=str(exc),
                details={**details, "reasonKind": "dependency-unavailable"},
            )
        except _DriverError as exc:
            return RuntimeExecutorAvailability(
                False,
                reason=f"No {self.api.label} device is available: {exc}.",
                details={**details, "reasonKind": "device-unavailable"},
            )
        return RuntimeExecutorAvailability(
            True, details={**details, "reasonKind": "available", "device": name}
        )

    def load_artifact(self, adapter, state, module_path) -> bytes:
        _ = adapter, state
        try:
            return Path(module_path).read_bytes()
        except OSError as exc:
            raise self._setup_error(
                f"{self.api.label} module could not be read: {exc}",
                "artifact-unreadable",
                modulePath=str(module_path),
            ) from exc

    def dispatch(self, adapter, state, request: NativeRuntimeDispatchRequest):
        image = request.loaded_artifact
        if not isinstance(image, bytes):
            image = self.load_artifact(adapter, state, request.module_path)
        if not request.entry_point:
            raise self._setup_error(
                f"{self.api.label} dispatch requires an entry point.",
                "entry-point-invalid",
            )
        groups = _workgroup_count(request, target=self.api.label)
        local = self._workgroup_size(request)
        try:
            source = Path(request.artifact_path).read_text(encoding="utf-8")
            declared = interface.read_interface(source, request.entry_point)
        except (OSError, UnicodeDecodeError, InterfaceError) as exc:
            raise self._setup_error(
                f"{self.api.label} artifact cannot be bound: {exc}",
                "artifact-interface-invalid",
                entryPoint=request.entry_point,
            ) from exc
        buffers = self._buffers(request.buffers, declared)
        driver = self._driver()
        try:
            with driver.context(self.device), driver.module(image) as module:
                outputs = self._run(
                    driver, module, image, request, declared, buffers, groups, local
                )
            device = driver.device_name(self.device)
        except RuntimeExecutionError:
            raise
        except InterfaceError as exc:
            raise self._setup_error(
                f"{self.api.label} artifact cannot be bound: {exc}",
                "resource-layout-unsupported",
            ) from exc
        except _DriverError as exc:
            raise RuntimeAdapterDispatchError(
                f"{self.api.label} dispatch failed: {exc}.",
                details={
                    "target": self.target,
                    "runtime": self.name,
                    "reasonKind": "dispatch-failed",
                    "entryPoint": request.entry_point,
                },
            ) from exc
        if state is not None:
            state.details[f"{self.target}Runtime"] = {
                "device": device,
                "moduleSHA256": hashlib.sha256(image).hexdigest(),
                "workgroupCount": list(groups),
                "workgroupSize": list(local),
                "bufferCount": len(buffers),
            }
        return outputs

    def _setup_error(self, message, reason, **details):
        return RuntimeAdapterSetupError(
            message, details={"target": self.target, "reasonKind": reason, **details}
        )

    def _driver(self) -> _Driver:
        if self._loaded is None:
            names = (
                self.api.windows_libraries
                if sys.platform == "win32"
                else self.api.libraries
            )
            for name in names:
                try:
                    self._loaded = _Driver(self.api, self._library_loader(name))
                    break
                except OSError:
                    continue
            else:
                raise RuntimeExecutorUnavailable(
                    f"The {self.api.label} driver library is unavailable ({', '.join(names)})."
                )
        return self._loaded

    def _workgroup_size(self, request) -> tuple[int, int, int]:
        size = tuple(request.dispatch.workgroup_size)
        if not size or any(type(value) is not int or value < 1 for value in size):
            raise self._setup_error(
                f"{self.api.label} dispatch requires the size of a workgroup, which its kernel does not declare.",
                "workgroup-size-invalid",
            )
        return (*size, 1, 1)[:3]

    def _buffers(self, bindings, declared: KernelInterface) -> list[_Buffer]:
        buffers, outputs, places = [], set(), set()
        for name, binding in bindings.items():
            buffer = self._buffer(name, binding)
            self._locate(buffer, binding, declared)
            place = buffer.parameter or id(buffer.resource)
            if place in places or (buffer.output and buffer.output in outputs):
                raise self._setup_error(
                    f"{self.api.label} buffers need places and output names of their own.",
                    "buffer-binding-invalid",
                    resource=name,
                )
            places.add(place)
            if buffer.output:
                outputs.add(buffer.output)
            buffers.append(buffer)
        for buffer in buffers:
            view = buffer.allocation
            if view is not None and buffer.parameter is None:
                sharing = [
                    other.name
                    for other in buffers
                    if other.allocation is not None
                    and other.allocation.allocation_id == view.allocation_id
                ]
                if len(sharing) > 1 and buffer.resource.kind != "buffer":
                    raise self._setup_error(
                        f"{self.api.label} blocks cannot share an allocation, because their layout is converted.",
                        "allocation-view-unsupported",
                        resource=buffer.name,
                    )
        bound = {buffer.parameter for buffer in buffers}
        missing = [p.name for p in declared.parameters if p.name not in bound]
        if missing:
            raise self._setup_error(
                f"The kernel parameters {', '.join(missing)} have no value.",
                "kernel-parameter-unbound",
                parameters=missing,
            )
        return buffers

    def _buffer(self, name: str, binding: NativeRuntimeBufferBinding) -> _Buffer:
        _validate_input_observation_binding(binding)
        resource, label = binding.binding, self.api.label
        if resource.kind not in _STORAGE_KINDS | _UNIFORM_KINDS:
            raise RuntimeExecutorUnavailable(
                f"{label} compute runtime supports buffer resources only: {name}."
            )
        dtype = _normalize_dtype(binding.dtype, target=label)
        count = _native_buffer_element_count(binding)
        if binding.value is None:
            payload = bytes(count * _dtype_size(dtype))
        else:
            payload = _native_buffer_payload(
                binding, dtype, expected_count=count, target=label
            )
        readback = _binding_requires_readback(binding) or binding.observe_input
        return _Buffer(
            name=name,
            payload=payload,
            dtype=dtype,
            shape=tuple(int(value) for value in binding.shape),
            encoding=_buffer_readback_encoding(binding, dtype),
            output=(_runtime_value_name(binding) or name) if readback else None,
            observed=binding.observe_input,
            allocation=binding.allocation,
            kind=resource.kind,
        )

    def _locate(self, buffer: _Buffer, binding, declared: KernelInterface) -> None:
        """Finds the kernel parameter or the global that holds ``buffer``: by its name, then by its binding."""
        names = {buffer.name, binding.binding.name} - {None}
        found = [p.name for p in declared.parameters if p.name in names]
        if len(found) == 1:
            buffer.parameter = found[0]
            return
        uniform = buffer.kind in _UNIFORM_KINDS
        kinds = _BLOCK_KINDS if uniform else _BUFFER_KINDS
        resources = [r for r in declared.resources if r.kind in kinds]
        found = [r for r in resources if r.name in names]
        if not found and binding.binding.binding is not None:
            place = (
                _int_field(binding.binding.set, default=0),
                _int_field(binding.binding.binding),
            )
            found = [r for r in resources if (r.set or 0, r.binding) == place]
        if len(found) != 1 or not found[0].variables:
            raise self._setup_error(
                f"The {self.api.label} artifact declares no single place for the resource {buffer.name}.",
                "buffer-binding-undeclared",
                resource=buffer.name,
            )
        if buffer.output and not buffer.observed and uniform:
            raise self._setup_error(
                f"{self.api.label} outputs need a storage buffer.",
                "resource-access-mismatch",
                resource=buffer.name,
            )
        buffer.resource = found[0]

    def _run(
        self, driver, module, image, request, declared, buffers, groups, local
    ) -> dict[str, Any]:
        memory = _Memory(driver)
        readers, arguments = {}, {}
        try:
            self._write_constants(driver, module, request, declared)
            for buffer in buffers:
                if buffer.parameter is not None:
                    by_address = next(
                        p.by_address
                        for p in declared.parameters
                        if p.name == buffer.parameter
                    )
                    if not by_address:
                        arguments[buffer.parameter] = buffer.payload
                        readers[buffer.name] = lambda data=buffer.payload: data
                        continue
                    address, readers[buffer.name] = self._raw(memory, buffer)
                    arguments[buffer.parameter] = address.to_bytes(8, "little")
                elif buffer.resource.kind == "cbuffer":
                    readers[buffer.name] = self._write_uniforms(
                        driver, module, buffer, declared
                    )
                elif buffer.resource.kind == "glsl_buffer_block":
                    readers[buffer.name] = self._write_block(
                        memory, module, buffer, declared
                    )
                else:
                    address, readers[buffer.name] = self._raw(memory, buffer)
                    self._store(
                        driver,
                        module,
                        buffer.resource.variables[0].name,
                        address.to_bytes(8, "little"),
                    )
            driver.launch(
                module,
                self._kernel_symbol(image, request.entry_point),
                groups,
                local,
                [arguments[parameter.name] for parameter in declared.parameters],
            )
            return {
                buffer.output: buffer.readback(readers[buffer.name](), self.api.label)
                for buffer in buffers
                if buffer.output is not None
            }
        finally:
            memory.release()

    def _kernel_symbol(self, image: bytes, entry_point: str) -> str:
        """The name of the kernel in the module: a HIP kernel has a mangled one, whose descriptor ends in ``.kd``."""
        if self.target != "hip":
            return entry_point
        name = re.escape(entry_point.encode())
        found = set(
            re.findall(
                rb"\0((?:_Z%d)?%s\w*)\.kd\0" % (len(entry_point), name),
                image,
            )
        )
        plain = {symbol for symbol in found if symbol == entry_point.encode()}
        found = plain or {symbol for symbol in found if symbol.startswith(b"_Z")}
        if len(found) != 1:
            raise self._setup_error(
                f"The HIP module has no single kernel named {entry_point}.",
                "entry-point-invalid",
                entryPoint=entry_point,
            )
        return found.pop().decode()

    def _store(self, driver, module, name: str, data: bytes) -> int:
        address, size = driver.variable(module, name)
        if size != len(data):
            raise self._setup_error(
                f"The {self.api.label} variable {name} has {size} bytes, and its value has {len(data)}.",
                "resource-size-mismatch",
                variable=name,
            )
        driver.write(address, data)
        return address

    def _raw(self, memory: _Memory, buffer: _Buffer):
        """Places the bytes of ``buffer`` as they are. Views of one allocation share its memory."""
        view, size, driver = buffer.allocation, len(buffer.payload), memory.driver
        if view is None:
            address = memory.place(buffer.payload)
            return address, lambda: driver.read(address, size)
        offset, total = view.byte_offset, view.allocation_byte_length
        length = size if view.byte_length is None else view.byte_length
        total = offset + length if total is None else total
        if length < size or offset + length > total:
            raise self._setup_error(
                f"{self.api.label} allocation view does not hold its buffer.",
                "allocation-view-out-of-bounds",
                resource=buffer.name,
                allocationId=view.allocation_id,
            )
        shared = memory.shared.get(view.allocation_id)
        if shared is None:
            shared = memory.place(bytes(total)), bytearray(total), bytearray(total)
            memory.shared[view.allocation_id] = shared
        base, data, written = shared
        end = offset + size
        if end > len(data) or any(
            written[index] and data[index] != buffer.payload[index - offset]
            for index in range(offset, end)
        ):
            raise self._setup_error(
                f"{self.api.label} views of one allocation disagree on its size or its values.",
                "allocation-upload-conflict",
                resource=buffer.name,
                allocationId=view.allocation_id,
            )
        data[offset:end] = buffer.payload
        written[offset:end] = b"\1" * size
        driver.write(base + offset, buffer.payload)
        return base + offset, lambda: driver.read(base + offset, size)

    def _layouts(self, buffer: _Buffer) -> tuple[Layout, Layout]:
        """The layout that the values of a block have, and the one of the generated C++ declarations."""
        resource, view = buffer.resource, buffer.allocation
        if view is not None and (
            view.byte_offset
            or view.allocation_byte_length not in (None, len(buffer.payload))
        ):
            raise self._setup_error(
                f"{self.api.label} blocks cannot share an allocation, because their layout is converted.",
                "allocation-view-unsupported",
                resource=buffer.name,
            )
        name = resource.layout or "std140"
        if resource.kind == "cbuffer" and resource.register is not None:
            name = "hlsl"
        elif buffer.kind == "push-constant":
            name = "std430"
        if name not in {"std140", "std430", "hlsl"}:
            raise InterfaceError(f"The block layout '{name}' is not known.")
        return Layout(name), Layout("c", self.api.vector_alignment)

    def _write_uniforms(self, driver, module, buffer: _Buffer, declared):
        layouts, structures = self._layouts(buffer), declared.structures
        members = buffer.resource.variables
        for offset, member in interface.offsets_of(members, layouts[0], structures):
            size = interface.size_of(
                member.type_name, member.dims, layouts[0], structures
            )
            data = buffer.payload[offset : offset + size]
            if len(data) != size:
                raise self._short(buffer, offset + size)
            self._store(
                driver,
                module,
                member.name,
                interface.convert(
                    data, member.type_name, member.dims, layouts, structures
                ),
            )
        return lambda: buffer.payload

    def _short(self, buffer: _Buffer, size: int):
        return self._setup_error(
            f"The value of {buffer.name} has {len(buffer.payload)} bytes, and its block needs {size}.",
            "resource-size-mismatch",
            resource=buffer.name,
        )

    def _write_block(self, memory: _Memory, module, buffer: _Buffer, declared):
        """Fills the structure of a storage block, whose runtime array lives in memory of its own."""
        driver, structures = memory.driver, declared.structures
        source, native = layouts = self._layouts(buffer)
        variable = buffer.resource.variables[0]
        members = structures.get(variable.type_name)
        if members is None or variable.dims or variable.pointer:
            raise InterfaceError(
                f"The storage block '{buffer.name}' is not a structure."
            )
        places = interface.offsets_of(members, native, structures)
        block = bytearray(driver.variable(module, variable.name)[1])
        parts = []
        for (offset, member), (place, _) in zip(
            interface.offsets_of(members, source, structures), places, strict=True
        ):
            if member.pointer:
                stride = interface.stride_of(member.type_name, source, structures)
                count, rest = divmod(max(len(buffer.payload) - offset, 0), stride)
                if rest:
                    raise self._short(buffer, offset + (count + 1) * stride)
                dims, size = (count,), count * stride
            else:
                dims = member.dims
                size = interface.size_of(member.type_name, dims, source, structures)
            data = buffer.payload[offset : offset + size]
            if len(data) != size:
                raise self._short(buffer, offset + size)
            data = interface.convert(data, member.type_name, dims, layouts, structures)
            address = None
            if member.pointer:
                address = memory.place(data)
                parts.append((offset, size, member, dims, address, len(data)))
                data = address.to_bytes(8, "little")
            else:
                parts.append((offset, size, member, dims, None, len(data)))
            if place + len(data) > len(block):
                raise self._setup_error(
                    f"The {self.api.label} structure of {buffer.name} is smaller than its members.",
                    "resource-size-mismatch",
                    resource=buffer.name,
                )
            block[place : place + len(data)] = data
        address = self._store(driver, module, variable.name, bytes(block))

        def read() -> bytes:
            result = bytearray(buffer.payload)
            for (place, _), part in zip(places, parts, strict=True):
                offset, size, member, dims, tail, length = part
                start = address + place if tail is None else tail
                result[offset : offset + size] = interface.convert(
                    driver.read(start, length),
                    member.type_name,
                    dims,
                    (native, source),
                    structures,
                    target=result[offset : offset + size],
                )
            return bytes(result)

        return read

    def _write_constants(self, driver, module, request, declared) -> None:
        for name, binding in request.constants.items():
            value = binding.value
            member = declared.variables.get(name)
            if member is None or member.dims or member.pointer:
                literal = declared.constants.get(name)
                if literal is not None and _same_constant(literal, value):
                    continue
                raise self._setup_error(
                    f"The {self.api.label} artifact has no variable for the constant {name}. Its value is fixed when "
                    "the artifact is translated.",
                    "constant-not-writable",
                    constant=name,
                )
            self._store(driver, module, name, _constant_bytes(member.type_name, value))


def _same_constant(literal: str, value: Any) -> bool:
    text = literal.strip().strip("()")
    if text in {"true", "false"}:
        return (text == "true") == bool(value)
    try:
        number = float(text.rstrip("uUlLfF")) if "x" not in text else int(text, 16)
    except ValueError:
        return False
    return type(value) in (bool, int, float) and number == value


def _constant_bytes(type_name: str, value: Any) -> bytes:
    kinds = {
        "bool": ctypes.c_bool,
        "int": ctypes.c_int32,
        "uint": ctypes.c_uint32,
        "unsigned int": ctypes.c_uint32,
        "short": ctypes.c_int16,
        "ushort": ctypes.c_uint16,
        "unsigned short": ctypes.c_uint16,
        "char": ctypes.c_int8,
        "signed char": ctypes.c_int8,
        "uchar": ctypes.c_uint8,
        "unsigned char": ctypes.c_uint8,
        "float": ctypes.c_float,
        "long long": ctypes.c_int64,
        "int64_t": ctypes.c_int64,
        "unsigned long long": ctypes.c_uint64,
        "uint64_t": ctypes.c_uint64,
        "double": ctypes.c_double,
    }
    kind = kinds.get(type_name)
    if kind is None or type(value) not in (bool, int, float):
        raise InterfaceError(f"A constant of the type '{type_name}' cannot be set.")
    if type(value) is float and kind not in (ctypes.c_float, ctypes.c_double):
        raise InterfaceError(f"The constant value {value} is no '{type_name}'.")
    return bytes(kind(value))


class CudaComputeRuntime(_ComputeRuntime):
    """Runs the PTX or cubin of a CUDA artifact on an NVIDIA device through the CUDA driver library."""

    api = CUDA_API
    name = "cuda-compute-runtime"


class HipComputeRuntime(_ComputeRuntime):
    """Runs the code object of a HIP artifact on an AMD device through the HIP runtime library."""

    api = HIP_API
    name = "hip-compute-runtime"
