"""Runtime verification harness for translated project artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from crosstl.project import constant_memory
from crosstl.project.buffer_requirements import valid_minimum_binding_size
from crosstl.project.directx_toolchain import (
    dxc_compiler_arguments_for_source,
    dxc_profile_for_source,
    dxc_specialization_arguments,
)
from crosstl.project.native_module_cache import ValidatedModuleCache
from crosstl.project.runtime_value_encoding import validate_value_encoding
from crosstl.project.runtime_values import NONFINITE_FLOAT_TOKENS, flatten_values
from crosstl.project.storage_record_layout import validate_storage_record_layout
from crosstl.translator.codegen import normalize_backend_name

RUNTIME_VERIFICATION_FIXTURES_KIND = "crosstl-runtime-verification-fixtures"
RUNTIME_VERIFICATION_REPORT_KIND = "crosstl-runtime-verification-report"
RUNTIME_TEST_FIXTURE_METADATA_KIND = "crosstl-project-runtime-fixture-metadata"
RUNTIME_TEST_MANIFEST_KIND = "crosstl-project-runtime-test-manifest"
RUNTIME_TEST_PLAN_KIND = "crosstl-project-runtime-test-plan"
RUNTIME_TEST_REPORT_KIND = "crosstl-project-runtime-test-report"
RUNTIME_VERIFICATION_SCHEMA_VERSION = 1

PASSED = "passed"
SKIPPED = "skipped"
UNAVAILABLE = "unavailable"
TRANSLATION_FAILED = "translation-failed"
RUNTIME_FAILED = "runtime-failed"
COMPARISON_FAILED = "comparison-failed"
EXECUTOR_OK_STATUSES = frozenset(("ok", PASSED, "success"))
EXECUTOR_SKIPPED_STATUSES = frozenset((SKIPPED, "skip"))
EXECUTOR_UNAVAILABLE_STATUSES = frozenset((UNAVAILABLE, "not-available"))
EXECUTOR_FAILED_STATUSES = frozenset(("failed", "error", RUNTIME_FAILED))
RUNTIME_TEST_DEFAULT_ADAPTERS = {
    "cuda": {
        "adapterKind": "cuda-runtime-probe",
        "platformClass": "native-compute",
        "requiredTools": ("nvcc",),
    },
    "directx": {
        "adapterKind": "directx-runtime-probe",
        "platformClass": "native-graphics",
        "requiredTools": ("dxc",),
    },
    "hip": {
        "adapterKind": "hip-runtime-probe",
        "platformClass": "native-compute",
        "requiredTools": ("hipcc",),
    },
    "metal": {
        "adapterKind": "metal-runtime-probe",
        "platformClass": "native-graphics",
        "requiredTools": ("xcrun",),
    },
    "mojo": {
        "adapterKind": "mojo-runtime-probe",
        "platformClass": "native-compute",
        "requiredTools": ("mojo",),
    },
    "opengl": {
        "adapterKind": "opengl-runtime-probe",
        "platformClass": "native-graphics",
        "requiredTools": ("glslangValidator",),
    },
    "rust": {
        "adapterKind": "rust-gpu-runtime-probe",
        "platformClass": "native-compute",
        "requiredTools": ("rustc",),
    },
    "slang": {
        "adapterKind": "slang-runtime-probe",
        "platformClass": "native-compute",
        "requiredTools": ("slangc",),
    },
    "vulkan": {
        "adapterKind": "vulkan-runtime-probe",
        "platformClass": "native-graphics",
        "requiredTools": ("spirv-val", "spirv-as"),
    },
    "webgl": {
        "adapterKind": "webgl-runtime-probe",
        "platformClass": "web-graphics",
        "requiredTools": ("glslangValidator",),
    },
    "wgsl": {
        "adapterKind": "webgpu-runtime-probe",
        "platformClass": "web-compute",
        "requiredTools": ("naga",),
    },
}
RUNTIME_METADATA_READY_STATUSES = frozenset(("available", "not-applicable"))
RUNTIME_METADATA_INCOMPLETE_STATUSES = frozenset(("partial", "unavailable"))


class RuntimeVerificationError(ValueError):
    """Base runtime verification error."""


class RuntimeExecutorUnavailable(RuntimeVerificationError):
    """Raised by executors when their backend runtime is not available."""


class RuntimeExecutorSkipped(RuntimeVerificationError):
    """Raised by executors when a fixture should be skipped."""


class RuntimeExecutionError(RuntimeVerificationError):
    """Raised by executors for backend runtime integration failures."""

    failure_phase = "runtime"
    diagnostic_code = "project.runtime-verification.executor-failed"

    def __init__(
        self,
        message: str,
        *,
        failure_phase: str | None = None,
        diagnostic_code: str | None = None,
        details: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.failure_phase = failure_phase or self.failure_phase
        self.diagnostic_code = diagnostic_code or self.diagnostic_code
        self.details = dict(details or {})


class RuntimeAdapterSetupError(RuntimeExecutionError):
    """Raised when native adapter setup fails before artifact validation."""

    failure_phase = "runtime-setup"
    diagnostic_code = "project.runtime-verification.adapter-setup-failed"


class RuntimeAdapterValidationError(RuntimeExecutionError):
    """Raised when native adapter shader validation fails."""

    failure_phase = "runtime-validation"
    diagnostic_code = "project.runtime-verification.adapter-validation-failed"


class RuntimeAdapterDispatchError(RuntimeExecutionError):
    """Raised when native adapter dispatch or readback fails."""

    failure_phase = "runtime-dispatch"
    diagnostic_code = "project.runtime-verification.adapter-dispatch-failed"


@dataclass(frozen=True)
class RuntimeTolerance:
    """Absolute and relative tolerance for output comparison."""

    absolute: float = 0.0
    relative: float = 0.0

    def to_json(self) -> dict[str, float]:
        return {"absolute": self.absolute, "relative": self.relative}


@dataclass(frozen=True)
class RuntimeAllocationView:
    """A typed fixture view into one stable native allocation."""

    allocation_id: str
    byte_offset: int = 0
    byte_length: int | None = None
    allocation_byte_length: int | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.allocation_id,
            "byteOffset": self.byte_offset,
        }
        if self.byte_length is not None:
            payload["byteLength"] = self.byte_length
        if self.allocation_byte_length is not None:
            payload["allocationByteLength"] = self.allocation_byte_length
        return payload


@dataclass(frozen=True)
class RuntimeValue:
    """Repository-neutral tensor, buffer, image, or scalar fixture value."""

    name: str
    kind: str = "buffer"
    dtype: str | None = None
    shape: tuple[int, ...] = field(default_factory=tuple)
    values: Any = None
    tolerance: RuntimeTolerance | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    allocation: RuntimeAllocationView | None = None
    encoding: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.dtype is not None:
            payload["dtype"] = self.dtype
        if self.shape:
            payload["shape"] = list(self.shape)
        if self.values is not None:
            payload["values"] = self.values
        if self.encoding is not None:
            payload["encoding"] = self.encoding
        if self.tolerance is not None:
            payload["tolerance"] = self.tolerance.to_json()
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        if self.allocation is not None:
            payload["allocation"] = self.allocation.to_json()
        return payload


@dataclass(frozen=True)
class RuntimeArtifactSelector:
    """Select a translated artifact by stable source, target, and variant metadata."""

    source: str | None = None
    target: str | None = None
    variant: str | None = None
    stage: str | None = None
    path: str | None = None
    artifact_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for field_name, value in (
            ("source", self.source),
            ("target", self.target),
            ("variant", self.variant),
            ("stage", self.stage),
            ("path", self.path),
            ("id", self.artifact_id),
        ):
            if value is not None:
                payload[field_name] = value
        return payload


@dataclass(frozen=True)
class RuntimeArtifactIdentity:
    """Artifact identity pinned when a native runtime request is built."""

    size_bytes: int
    hash_value: str
    hash_algorithm: str = "sha256"
    artifact_id: str | None = None
    variant: str | None = None
    variant_key: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sizeBytes": self.size_bytes,
            "hash": {
                "algorithm": self.hash_algorithm,
                "value": self.hash_value,
            },
        }
        for value, field_name in (
            (self.artifact_id, "id"),
            (self.variant, "variant"),
            (self.variant_key, "variantKey"),
        ):
            if value is not None:
                payload[field_name] = value
        return payload


@dataclass(frozen=True)
class RuntimeEntryPoint:
    """Backend-neutral entry-point metadata required by runtime adapters."""

    name: str
    stage: str | None = None
    execution_config: Mapping[str, Any] = field(default_factory=dict)
    workgroup_size: tuple[Any, ...] = field(default_factory=tuple)
    parameters: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name}
        if self.stage is not None:
            payload["stage"] = self.stage
        if self.execution_config:
            payload["executionConfig"] = dict(self.execution_config)
        if self.workgroup_size:
            payload["workgroupSize"] = list(self.workgroup_size)
        if self.parameters:
            payload["parameters"] = [dict(parameter) for parameter in self.parameters]
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeResourceBinding:
    """Backend-neutral resource binding consumed by a runtime adapter."""

    binding_id: str | None = None
    name: str | None = None
    kind: str | None = None
    type_name: str | None = None
    set: Any = None
    binding: Any = None
    index: int | None = None
    access: str | None = None
    value: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for field_name, value in (
            ("id", self.binding_id),
            ("name", self.name),
            ("kind", self.kind),
            ("type", self.type_name),
            ("set", self.set),
            ("binding", self.binding),
            ("index", self.index),
            ("access", self.access),
            ("value", self.value),
        ):
            if value is not None:
                payload[field_name] = value
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeSpecializationConstant:
    """Specialization or function constant value for adapter execution."""

    name: str | None = None
    constant_id: Any = None
    kind: str = "specialization-constant"
    dtype: str | None = None
    source_type: str | None = None
    value: Any = None
    default: Any = None
    required: bool = False
    overridden: bool | None = None
    override_status: str | None = None
    status: str | None = None
    value_provenance: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind, "required": self.required}
        if self.name is not None:
            payload["name"] = self.name
        if self.constant_id is not None:
            payload["id"] = self.constant_id
        if self.dtype is not None:
            payload["dtype"] = self.dtype
        if self.source_type is not None:
            payload["sourceType"] = self.source_type
        if self.value is not None:
            payload["value"] = self.value
        if self.default is not None:
            payload["default"] = self.default
        if self.overridden is not None:
            payload["overridden"] = self.overridden
        if self.override_status is not None:
            payload["overrideStatus"] = self.override_status
        if self.status is not None:
            payload["status"] = self.status
        if self.value_provenance:
            payload["valueProvenance"] = dict(self.value_provenance)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeDispatchGeometry:
    """Backend-neutral dispatch geometry for kernel execution."""

    entry_point: str | None = None
    workgroup_size: tuple[Any, ...] = field(default_factory=tuple)
    workgroup_count: tuple[int, ...] = field(default_factory=tuple)
    global_size: tuple[int, ...] = field(default_factory=tuple)
    grid_size: tuple[int, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    thread_grid_size: tuple[int, ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.entry_point is not None:
            payload["entryPoint"] = self.entry_point
        if self.workgroup_size:
            payload["workgroupSize"] = list(self.workgroup_size)
        if self.workgroup_count:
            payload["workgroupCount"] = list(self.workgroup_count)
        if self.global_size:
            payload["globalSize"] = list(self.global_size)
        if self.grid_size:
            payload["gridSize"] = list(self.grid_size)
        if self.thread_grid_size:
            payload["threadGridSize"] = list(self.thread_grid_size)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeValidationHook:
    """Validation hook expected before, during, or after adapter execution."""

    name: str
    phase: str = "pre-run"
    required: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "phase": self.phase,
            "required": self.required,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeAdapterContract:
    """Backend-neutral contract runtime adapters use to execute an artifact."""

    contract_id: str | None = None
    entry_points: tuple[RuntimeEntryPoint, ...] = field(default_factory=tuple)
    resource_bindings: tuple[RuntimeResourceBinding, ...] = field(default_factory=tuple)
    specialization_constants: tuple[RuntimeSpecializationConstant, ...] = field(
        default_factory=tuple
    )
    dispatch: RuntimeDispatchGeometry | None = None
    validation_hooks: tuple[RuntimeValidationHook, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.contract_id is not None:
            payload["id"] = self.contract_id
        if self.entry_points:
            payload["entryPoints"] = [
                entry_point.to_json() for entry_point in self.entry_points
            ]
        if self.resource_bindings:
            payload["resourceBindings"] = [
                binding.to_json() for binding in self.resource_bindings
            ]
        if self.specialization_constants:
            payload["specializationConstants"] = [
                constant.to_json() for constant in self.specialization_constants
            ]
        if self.dispatch is not None:
            dispatch = self.dispatch.to_json()
            if dispatch:
                payload["dispatch"] = dispatch
        if self.validation_hooks:
            payload["validationHooks"] = [
                hook.to_json() for hook in self.validation_hooks
            ]
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeExecutionStep:
    """A planned compile, load, or adapter action for a translated artifact."""

    phase: str
    action: str
    status: str = "planned"
    command: tuple[str, ...] = field(default_factory=tuple)
    artifact_path: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "phase": self.phase,
            "action": self.action,
            "status": self.status,
        }
        if self.command:
            payload["command"] = list(self.command)
        if self.artifact_path is not None:
            payload["artifactPath"] = self.artifact_path
        if self.details:
            payload["details"] = dict(self.details)
        if self.diagnostics:
            payload["diagnostics"] = [
                dict(diagnostic) for diagnostic in self.diagnostics
            ]
        return payload


@dataclass(frozen=True)
class RuntimeBoundResource:
    """Fixture value selected for a resource binding before adapter execution."""

    binding: RuntimeResourceBinding
    value: RuntimeValue | None = None
    source: str | None = None
    status: str = "bound"
    diagnostics: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    initial_value: RuntimeValue | None = None
    expected_output: RuntimeValue | None = None
    allocation: RuntimeAllocationView | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "binding": self.binding.to_json(),
            "status": self.status,
        }
        if self.value is not None:
            payload["value"] = _runtime_value_reference(self.value)
        if self.source is not None:
            payload["source"] = self.source
        if self.initial_value is not None:
            payload["initialValue"] = _runtime_value_reference(self.initial_value)
        if self.expected_output is not None:
            payload["expectedOutput"] = _runtime_value_reference(self.expected_output)
        if self.allocation is not None:
            payload["allocation"] = self.allocation.to_json()
        if self.diagnostics:
            payload["diagnostics"] = [
                dict(diagnostic) for diagnostic in self.diagnostics
            ]
        return payload


@dataclass(frozen=True)
class RuntimeBoundConstant:
    """Specialization or function constant value selected for execution."""

    constant: RuntimeSpecializationConstant
    value: Any = None
    source: str | None = None
    status: str = "bound"
    diagnostics: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "constant": self.constant.to_json(),
            "status": self.status,
        }
        if self.value is not None:
            payload["value"] = self.value
        if self.source is not None:
            payload["source"] = self.source
        if self.diagnostics:
            payload["diagnostics"] = [
                dict(diagnostic) for diagnostic in self.diagnostics
            ]
        return payload


@dataclass(frozen=True)
class RuntimeExecutionPlan:
    """Prepared backend-neutral execution data derived from artifact metadata."""

    artifact: Mapping[str, Any]
    artifact_path: Path | None
    compile_steps: tuple[RuntimeExecutionStep, ...] = field(default_factory=tuple)
    load_steps: tuple[RuntimeExecutionStep, ...] = field(default_factory=tuple)
    resource_bindings: tuple[RuntimeBoundResource, ...] = field(default_factory=tuple)
    constant_bindings: tuple[RuntimeBoundConstant, ...] = field(default_factory=tuple)
    dispatch: RuntimeDispatchGeometry | None = None
    diagnostics: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "artifact": _artifact_result_payload(self.artifact),
            "compileSteps": [step.to_json() for step in self.compile_steps],
            "loadSteps": [step.to_json() for step in self.load_steps],
            "resourceBindings": [
                binding.to_json() for binding in self.resource_bindings
            ],
            "constantBindings": [
                binding.to_json() for binding in self.constant_bindings
            ],
            "diagnostics": [dict(diagnostic) for diagnostic in self.diagnostics],
        }
        if self.artifact_path is not None:
            payload["artifactPath"] = str(self.artifact_path)
        if self.dispatch is not None:
            payload["dispatch"] = self.dispatch.to_json()
        return payload


@dataclass(frozen=True)
class _NativeRuntimeUploadSnapshot:
    dtype: str
    shape: tuple[int, ...]
    encoding: str | None
    element_count: int
    payload: bytes

    def to_json(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "encoding": self.encoding,
            "elementCount": self.element_count,
            "sizeBytes": len(self.payload),
            "sha256": hashlib.sha256(self.payload).hexdigest(),
        }


@dataclass(frozen=True)
class NativeRuntimeBufferBinding:
    """Prepared native runtime buffer/image binding derived from fixture data."""

    name: str
    binding: RuntimeResourceBinding
    value: Any = None
    source: str | None = None
    dtype: str | None = None
    shape: tuple[int, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    expected_output: RuntimeValue | None = None
    allocation: RuntimeAllocationView | None = None
    encoding: str | None = None
    upload_snapshot: _NativeRuntimeUploadSnapshot | None = None
    observe_input: bool = False

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "binding": self.binding.to_json(),
        }
        if self.source is not None:
            payload["source"] = self.source
        if self.dtype is not None:
            payload["dtype"] = self.dtype
        if self.encoding is not None:
            payload["encoding"] = self.encoding
        if self.shape:
            payload["shape"] = list(self.shape)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        if self.expected_output is not None:
            payload["expectedOutput"] = _runtime_value_reference(self.expected_output)
        if self.allocation is not None:
            payload["allocation"] = self.allocation.to_json()
        if self.upload_snapshot is not None:
            payload["uploadSnapshot"] = self.upload_snapshot.to_json()
        if self.observe_input:
            payload["observeInput"] = True
        return payload


@dataclass(frozen=True)
class NativeRuntimeConstantBinding:
    """Prepared native runtime specialization or function constant binding."""

    name: str
    constant: RuntimeSpecializationConstant
    value: Any = None
    source: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "constant": self.constant.to_json(),
        }
        if self.value is not None:
            payload["value"] = self.value
        if self.source is not None:
            payload["source"] = self.source
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class NativeRuntimeDispatchRequest:
    """Native runtime dispatch payload passed from adapters to runtime drivers."""

    target: str
    artifact: Mapping[str, Any]
    artifact_path: Path
    module_path: Path
    loaded_artifact: Any
    buffers: Mapping[str, NativeRuntimeBufferBinding]
    constants: Mapping[str, NativeRuntimeConstantBinding]
    dispatch: RuntimeDispatchGeometry | None = None
    entry_point: str | None = None
    execution_config: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "target": self.target,
            "artifact": _artifact_result_payload(self.artifact),
            "artifactPath": str(self.artifact_path),
            "modulePath": str(self.module_path),
            "buffers": {
                name: binding.to_json() for name, binding in self.buffers.items()
            },
            "constants": {
                name: binding.to_json() for name, binding in self.constants.items()
            },
        }
        if self.entry_point is not None:
            payload["entryPoint"] = self.entry_point
        if self.execution_config:
            payload["executionConfig"] = dict(self.execution_config)
        if self.dispatch is not None:
            payload["dispatch"] = self.dispatch.to_json()
        return payload


@dataclass(frozen=True)
class NativeRuntimeValidationCommand:
    """Validation command executed before native runtime dispatch."""

    command: tuple[str, ...]
    action: str = "validate-native-runtime-artifact"
    input_text: str | None = None
    module_path: Path | None = None


@dataclass(frozen=True)
class _NativeRuntimeArtifactSnapshot:
    """Execution-boundary snapshot of one translated runtime artifact."""

    path: Path
    verification: Mapping[str, Any]


@dataclass(frozen=True)
class RuntimeFixture:
    """A runtime verification fixture bound to one translated artifact."""

    id: str
    selector: RuntimeArtifactSelector
    entry_point: str | None = None
    inputs: tuple[RuntimeValue, ...] = field(default_factory=tuple)
    expected_outputs: tuple[RuntimeValue, ...] = field(default_factory=tuple)
    default_tolerance: RuntimeTolerance = field(default_factory=RuntimeTolerance)
    adapter_contract: RuntimeAdapterContract | None = None
    executor: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "selector": self.selector.to_json(),
            "inputs": [value.to_json() for value in self.inputs],
            "expectedOutputs": [value.to_json() for value in self.expected_outputs],
            "defaultTolerance": self.default_tolerance.to_json(),
        }
        if self.executor is not None:
            payload["executor"] = self.executor
        if self.entry_point is not None:
            payload["entryPoint"] = self.entry_point
        if self.adapter_contract is not None:
            adapter_contract = self.adapter_contract.to_json()
            if adapter_contract:
                payload["runtimeAdapter"] = adapter_contract
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimePlatformRequirements:
    """Platform and dependency requirements for one runtime test adapter."""

    platform_class: str | None = None
    required_tools: tuple[str, ...] = field(default_factory=tuple)
    required_environment: tuple[str, ...] = field(default_factory=tuple)
    runtimes: tuple[str, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.platform_class is not None:
            payload["platformClass"] = self.platform_class
        if self.required_tools:
            payload["requiredTools"] = list(self.required_tools)
        if self.required_environment:
            payload["requiredEnvironment"] = list(self.required_environment)
        if self.runtimes:
            payload["runtimes"] = list(self.runtimes)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeTestAdapterSpec:
    """Runtime adapter entry referenced by project runtime tests."""

    adapter_id: str
    target: str | None = None
    executor: str | None = None
    adapter_kind: str | None = None
    platform_requirements: RuntimePlatformRequirements = field(
        default_factory=RuntimePlatformRequirements
    )
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.adapter_id}
        if self.target is not None:
            payload["target"] = self.target
        if self.executor is not None:
            payload["executor"] = self.executor
        if self.adapter_kind is not None:
            payload["adapterKind"] = self.adapter_kind
        platform_requirements = self.platform_requirements.to_json()
        if platform_requirements:
            payload["platformRequirements"] = platform_requirements
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeTestCase:
    """One project-level runtime test bound to an artifact selector and adapter."""

    fixture: RuntimeFixture
    adapter: str | None = None
    platform_requirements: RuntimePlatformRequirements = field(
        default_factory=RuntimePlatformRequirements
    )
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = self.fixture.to_json()
        if self.adapter is not None:
            payload["adapter"] = self.adapter
        platform_requirements = self.platform_requirements.to_json()
        if platform_requirements:
            payload["platformRequirements"] = platform_requirements
        if self.metadata:
            payload["metadata"] = {
                **dict(payload.get("metadata", {})),
                **dict(self.metadata),
            }
        return payload


@dataclass(frozen=True)
class RuntimeTestManifest:
    """Parsed project-level runtime test manifest."""

    adapters: tuple[RuntimeTestAdapterSpec, ...] = field(default_factory=tuple)
    test_cases: tuple[RuntimeTestCase, ...] = field(default_factory=tuple)
    artifact_manifest: str | None = None
    project_root: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": RUNTIME_TEST_MANIFEST_KIND,
            "adapters": [adapter.to_json() for adapter in self.adapters],
            "tests": [test_case.to_json() for test_case in self.test_cases],
        }
        if self.artifact_manifest is not None:
            payload["artifactManifest"] = self.artifact_manifest
        if self.project_root is not None:
            payload["projectRoot"] = self.project_root
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class RuntimeExecutionRequest:
    """Input passed to backend-specific runtime executors."""

    fixture: RuntimeFixture
    artifact: Mapping[str, Any]
    artifact_path: Path | None
    project_root: Path | None
    adapter_contract: RuntimeAdapterContract = field(
        default_factory=RuntimeAdapterContract
    )
    diagnostics: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    execution_plan: RuntimeExecutionPlan | None = None
    artifact_identity: RuntimeArtifactIdentity | None = None
    observed_inputs: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RuntimeExecutorAvailability:
    """Backend executor availability probe result."""

    available: bool
    reason: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeExecutorResult:
    """Backend executor output before tolerance comparison."""

    status: str = "ok"
    outputs: Any = field(default_factory=dict)
    message: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeExecutionState:
    """Mutable state used by RuntimeExecutionAdapter phase hooks."""

    request: RuntimeExecutionRequest
    plan: RuntimeExecutionPlan
    compiled_artifact: Any = None
    loaded_artifact: Any = None
    resource_values: dict[str, Any] = field(default_factory=dict)
    constant_values: dict[str, Any] = field(default_factory=dict)
    outputs: Any = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[Mapping[str, Any]] = field(default_factory=list)
    adapter_steps: list[RuntimeExecutionStep] = field(default_factory=list)
    temporary_directories: list[Any] = field(default_factory=list)

    def record_step(
        self,
        phase: str,
        action: str,
        *,
        status: str = PASSED,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.adapter_steps.append(
            RuntimeExecutionStep(
                phase=phase,
                action=action,
                status=status,
                artifact_path=(
                    str(self.plan.artifact_path)
                    if self.plan.artifact_path is not None
                    else None
                ),
                details=dict(details or {}),
            )
        )


@runtime_checkable
class RuntimeAdapter(Protocol):
    """Protocol implemented by backend or downstream runtime adapters."""

    name: str

    def is_available(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability: ...

    def run(self, request: RuntimeExecutionRequest) -> RuntimeExecutorResult: ...


class RuntimeExecutor:
    """Base class for backend-specific runtime executors."""

    name = "runtime-executor"

    def is_available(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability:
        return RuntimeExecutorAvailability(True)

    def run(self, request: RuntimeExecutionRequest) -> RuntimeExecutorResult:
        raise RuntimeExecutorUnavailable(
            "No runtime execution implementation is configured for "
            f"{request.artifact.get('target')}"
        )


class RuntimeDependencyProbeExecutor(RuntimeExecutor):
    """Metadata-only executor hook that reports dependency skip diagnostics."""

    def __init__(self, adapter: RuntimeTestAdapterSpec):
        self.adapter = adapter
        self.name = adapter.adapter_kind or "runtime-dependency-probe"

    @property
    def target(self) -> str | None:
        return self.adapter.target

    def run(self, request: RuntimeExecutionRequest) -> RuntimeExecutorResult:
        requirements = self.adapter.platform_requirements
        missing = _missing_platform_requirements(requirements)
        details = {
            "adapter": self.adapter.adapter_id,
            "target": self.adapter.target or request.artifact.get("target"),
            "platformRequirements": requirements.to_json(),
            "missingTools": missing["tools"],
            "missingEnvironment": missing["environment"],
        }
        if missing["tools"] or missing["environment"]:
            missing_labels = missing["tools"] + missing["environment"]
            return RuntimeExecutorResult(
                status=SKIPPED,
                message=(
                    "Runtime dependencies are unavailable: " + ", ".join(missing_labels)
                ),
                details=details,
            )
        return RuntimeExecutorResult(
            status=SKIPPED,
            message=(
                "Runtime adapter hook is metadata-only; provide a native "
                "executor to run this fixture."
            ),
            details=details,
        )


class RuntimeExecutionAdapter(RuntimeExecutor):
    """Reusable adapter pipeline for executing prepared runtime fixtures."""

    name = "runtime-execution-adapter"

    def run(self, request: RuntimeExecutionRequest) -> RuntimeExecutorResult:
        plan = request.execution_plan or prepare_runtime_execution(request)
        if _runtime_diagnostics_have_errors(plan.diagnostics):
            raise RuntimeExecutionError("Runtime execution plan contains setup errors.")

        state = RuntimeExecutionState(request=request, plan=plan)
        state.compiled_artifact = self.compile_artifact(state)
        state.loaded_artifact = self.load_artifact(state)
        state.resource_values = self.bind_resources(state)
        state.constant_values = self.bind_constants(state)
        dispatched_outputs = self.dispatch_fixture(state)
        if dispatched_outputs is not None:
            state.outputs = dispatched_outputs
        outputs = self.collect_outputs(state)
        return RuntimeExecutorResult(
            outputs=outputs,
            details={
                "runtimeExecution": plan.to_json(),
                "adapterSteps": [step.to_json() for step in state.adapter_steps],
                "adapterDiagnostics": [
                    dict(diagnostic) for diagnostic in state.diagnostics
                ],
                **state.details,
            },
        )

    def compile_artifact(self, state: RuntimeExecutionState) -> Any:
        state.record_step(
            "compile",
            "prepare-translated-artifact",
            details={"stepCount": len(state.plan.compile_steps)},
        )
        return state.plan.artifact_path

    def load_artifact(self, state: RuntimeExecutionState) -> Any:
        state.record_step(
            "load",
            "load-translated-artifact",
            details={"stepCount": len(state.plan.load_steps)},
        )
        return state.compiled_artifact

    def bind_resources(self, state: RuntimeExecutionState) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for resource in state.plan.resource_bindings:
            if resource.value is None:
                continue
            binding = resource.binding
            key = binding.name or binding.binding_id or str(binding.binding)
            values[key] = (
                None if resource.source == "expectedOutput" else resource.value.values
            )
        state.record_step(
            "bind",
            "bind-fixture-resources",
            details={"resourceCount": len(values)},
        )
        return values

    def bind_constants(self, state: RuntimeExecutionState) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for constant in state.plan.constant_bindings:
            key = constant.constant.name
            if key is None and constant.constant.constant_id is not None:
                key = str(constant.constant.constant_id)
            if key is not None and constant.value is not None:
                values[key] = constant.value
        state.record_step(
            "bind",
            "bind-runtime-constants",
            details={"constantCount": len(values)},
        )
        return values

    def dispatch_fixture(self, state: RuntimeExecutionState) -> Any:
        state.record_step("dispatch", "dispatch-fixture", status=UNAVAILABLE)
        raise RuntimeExecutorUnavailable(
            "Runtime execution adapter must implement dispatch_fixture."
        )

    def collect_outputs(self, state: RuntimeExecutionState) -> Any:
        state.record_step("collect", "collect-fixture-outputs")
        return state.outputs


class RuntimeParityAdapter:
    """Interface for backend adapters that execute translated runtime artifacts."""

    name = "runtime-parity-adapter"
    target: str | None = None
    targets: tuple[str, ...] = ()

    def is_available(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability:
        return RuntimeExecutorAvailability(True)

    def prepare_buffers(self, state: RuntimeExecutionState) -> Any:
        return dict(state.resource_values)

    def dispatch(self, state: RuntimeExecutionState, prepared_buffers: Any) -> Any:
        raise RuntimeExecutorUnavailable(
            "Runtime parity adapter must implement dispatch."
        )

    def collect_outputs(
        self, state: RuntimeExecutionState, dispatch_result: Any
    ) -> Any:
        return dispatch_result


class NativeRuntimeParityAdapter(RuntimeParityAdapter):
    """Reusable native parity adapter around a backend runtime driver."""

    name = "native-runtime-parity-adapter"
    target: str | None = None
    targets: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    supported_platforms: tuple[str, ...] = ()
    default_stage = "comp"

    def __init__(
        self,
        runtime: Any | None = None,
        *,
        required_tools: Sequence[str] | None = None,
        required_environment: Sequence[str] = (),
        supported_platforms: Sequence[str] | None = None,
        validate: bool = True,
        command_runner: Any | None = None,
        tool_resolver: Any | None = None,
        reuse_validated_modules: bool = False,
    ):
        if type(reuse_validated_modules) is not bool:
            raise TypeError("reuse_validated_modules must be a bool.")
        self.runtime = runtime
        self.validated_modules = (
            ValidatedModuleCache() if reuse_validated_modules else None
        )
        if required_tools is not None:
            self.required_tools = tuple(required_tools)
        self.required_environment = tuple(required_environment)
        if supported_platforms is not None:
            self.supported_platforms = tuple(supported_platforms)
        self.validate = validate
        self.command_runner = command_runner or _run_native_runtime_command
        self.tool_resolver = tool_resolver or shutil.which

    def is_available(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability:
        platform_details = self._platform_availability_details()
        if platform_details:
            return RuntimeExecutorAvailability(
                False,
                reason=platform_details["message"],
                details=platform_details,
            )
        required_tools = self._required_tools_for_request(request)
        missing_tools = [
            tool
            for tool in required_tools
            if self.validate and self._resolve_tool(tool) is None
        ]
        if missing_tools:
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "Native runtime validation tools are unavailable: "
                    + ", ".join(missing_tools)
                ),
                details={
                    "reasonKind": "tool-unavailable",
                    "target": self.target,
                    "missingTools": missing_tools,
                    "requiredTools": list(required_tools),
                },
            )
        missing_environment = [
            name for name in self.required_environment if not os.environ.get(name)
        ]
        if missing_environment:
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "Native runtime environment is unavailable: "
                    + ", ".join(missing_environment)
                ),
                details={
                    "reasonKind": "environment-unavailable",
                    "target": self.target,
                    "missingEnvironment": missing_environment,
                    "requiredEnvironment": list(self.required_environment),
                },
            )
        runtime_availability = self._runtime_availability(request)
        if not runtime_availability.available:
            return runtime_availability
        return RuntimeExecutorAvailability(
            True,
            details={
                "reasonKind": "available",
                "target": self.target,
                "requiredTools": list(required_tools),
                **dict(runtime_availability.details),
            },
        )

    def prepare_buffers(self, state: RuntimeExecutionState) -> Any:
        artifact_path = self._artifact_path(state)
        temp_handle = tempfile.TemporaryDirectory(prefix="crosstl-runtime-")
        state.temporary_directories.append(temp_handle)
        artifact_snapshot = self._snapshot_artifact(
            state,
            artifact_path,
            temp_dir=Path(temp_handle.name),
        )
        module_path = self._validate_artifact(
            state,
            artifact_snapshot.path,
            temp_dir=Path(temp_handle.name),
        )
        state.loaded_artifact = self._load_artifact(state, module_path)
        prepared = self._prepare_dispatch_request(state, artifact_path, module_path)
        from crosstl.translator.dispatch_region_contract import (
            DISPATCH_REGION_PREFIX,
            check_dispatch_region_geometry,
            parse_dispatch_region_header,
        )

        from .immutable_storage import check_native_immutable_snapshots
        from .metadata_preconditions import check_native_metadata_snapshots

        try:
            artifact_content = artifact_snapshot.path.read_bytes()
            region = (
                parse_dispatch_region_header(artifact_content.decode("utf-8"))
                if DISPATCH_REGION_PREFIX.rstrip().encode("ascii") in artifact_content
                else None
            )
            if region is not None and self.target not in {"directx", "opengl"}:
                raise ValueError(
                    "Dispatch region artifacts require DirectX or OpenGL execution."
                )
            check_dispatch_region_geometry(region, prepared.dispatch)
        except (ValueError, UnicodeError) as exc:
            raise RuntimeAdapterSetupError(
                str(exc),
                details={
                    "reasonKind": "dispatch-region-contract-invalid",
                    "target": self.target,
                },
            ) from exc
        if region is not None:
            state.details["dispatchRegion"] = region.to_json()
            state.record_step(
                "bind", "check-native-dispatch-region", details=region.to_json()
            )
        try:
            receipts = check_native_metadata_snapshots(
                artifact_snapshot.path, self.target, prepared.buffers
            )
        except (ValueError, UnicodeError) as exc:
            raise RuntimeAdapterSetupError(
                str(exc),
                details={
                    "reasonKind": "metadata-precondition-invalid",
                    "target": self.target,
                },
            ) from exc
        if receipts:
            state.details["metadataPreconditions"] = receipts
            state.record_step(
                "bind",
                "check-native-metadata-preconditions",
                details={"requirements": receipts},
            )
        try:
            immutable = check_native_immutable_snapshots(
                artifact_snapshot.path, self.target, prepared.buffers
            )
        except (ValueError, UnicodeError) as exc:
            raise RuntimeAdapterSetupError(
                str(exc),
                details={
                    "reasonKind": "immutable-storage-invalid",
                    "target": self.target,
                },
            ) from exc
        if immutable:
            state.details["immutableStorage"] = immutable
            state.record_step(
                "bind",
                "check-native-immutable-storage",
                details={"bindings": immutable},
            )
        state.details["nativeRuntimeDispatch"] = prepared.to_json()
        return prepared

    def dispatch(self, state: RuntimeExecutionState, prepared_buffers: Any) -> Any:
        dispatch = getattr(self.runtime, "dispatch", None)
        if not callable(dispatch):
            raise RuntimeExecutorUnavailable(
                f"No native runtime driver is configured for {self.target} dispatch."
            )
        observed = {
            name: binding
            for name, binding in prepared_buffers.buffers.items()
            if binding.observe_input
        }
        if observed and not getattr(self.runtime, "supports_input_observations", False):
            raise RuntimeAdapterSetupError(
                "Native runtime driver does not support input observations.",
                details={
                    "reasonKind": "input-observation-unsupported",
                    "target": self.target,
                },
            )
        try:
            result = dispatch(self, state, prepared_buffers)
            if not observed:
                return result
            return self._collect_input_observations(state, observed, result)
        except RuntimeExecutionError:
            raise
        except Exception as exc:
            raise RuntimeAdapterDispatchError(
                f"Native runtime dispatch failed: {exc}",
                details={
                    "target": self.target,
                    "runtime": self._runtime_name(),
                    "entryPoint": getattr(prepared_buffers, "entry_point", None),
                },
            ) from exc

    def _collect_input_observations(
        self,
        state: RuntimeExecutionState,
        bindings: Mapping[str, NativeRuntimeBufferBinding],
        result: Any,
    ) -> dict[str, Any]:
        if not isinstance(result, Mapping):
            raise RuntimeAdapterDispatchError(
                "Native input observations require named readbacks.",
                details={"reasonKind": "input-observation-missing"},
            )
        outputs = dict(result)
        observations = {}
        state.details["inputObservations"] = observations
        for name, binding in bindings.items():
            value_name = binding.metadata.get("runtimeValueName", name)
            packet = outputs.pop(value_name, None)
            snapshot = binding.upload_snapshot
            try:
                if not isinstance(packet, Mapping) or set(packet) != {
                    "observationBytes"
                }:
                    raise ValueError(
                        "Input observation is missing or has an invalid schema."
                    )
                encoded = packet["observationBytes"]
                if (
                    not isinstance(encoded, str)
                    or len(encoded) != len(snapshot.payload) * 2
                ):
                    raise ValueError("Input observation has an invalid byte length.")
                actual = bytes.fromhex(encoded)
                if len(actual) != len(snapshot.payload):
                    raise ValueError("Input observation has an invalid byte length.")
            except (ValueError, TypeError, AttributeError) as exc:
                raise RuntimeAdapterDispatchError(
                    str(exc),
                    details={
                        "reasonKind": "input-observation-invalid",
                        "resource": name,
                    },
                ) from exc
            receipt = {
                "binding": binding.binding.to_json(),
                "uploadSnapshot": snapshot.to_json(),
                "observedBytes": actual.hex(),
                "observedSHA256": hashlib.sha256(actual).hexdigest(),
                "unchanged": actual == snapshot.payload,
            }
            if binding.allocation is not None:
                receipt["allocation"] = binding.allocation.to_json()
            observations[value_name] = receipt
        changed = [
            name for name, receipt in observations.items() if not receipt["unchanged"]
        ]
        if changed:
            raise RuntimeAdapterDispatchError(
                "Read-only inputs changed during native execution.",
                details={
                    "reasonKind": "input-observation-changed",
                    "resources": changed,
                    "inputObservations": observations,
                },
            )
        return outputs

    def collect_outputs(
        self, state: RuntimeExecutionState, dispatch_result: Any
    ) -> Any:
        collect = getattr(self.runtime, "collect_outputs", None)
        if collect is None:
            collect = getattr(self.runtime, "read_outputs", None)
        if callable(collect):
            try:
                return collect(self, state, dispatch_result)
            except RuntimeExecutionError:
                raise
            except Exception as exc:
                raise RuntimeAdapterDispatchError(
                    f"Native runtime readback failed: {exc}",
                    details={"target": self.target, "runtime": self._runtime_name()},
                ) from exc
        return dispatch_result

    def validation_commands(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> tuple[NativeRuntimeValidationCommand, ...]:
        _ = state, artifact_path, temp_dir
        return ()

    def _platform_availability_details(self) -> dict[str, Any] | None:
        if not self.supported_platforms:
            return None
        if any(
            sys.platform.startswith(platform) for platform in self.supported_platforms
        ):
            return None
        platforms = list(self.supported_platforms)
        return {
            "reasonKind": "platform-unavailable",
            "target": self.target,
            "platform": sys.platform,
            "requiredPlatforms": platforms,
            "message": (
                "Native runtime platform is unavailable for "
                f"{self.target}: {sys.platform} not in {', '.join(platforms)}."
            ),
        }

    def _runtime_availability(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability:
        if self.runtime is None:
            return RuntimeExecutorAvailability(
                False,
                reason=f"No native runtime driver is configured for {self.target}.",
                details={
                    "reasonKind": "runtime-unavailable",
                    "target": self.target,
                    "runtime": None,
                },
            )
        probe = getattr(self.runtime, "is_available", None)
        if not callable(probe):
            return RuntimeExecutorAvailability(
                True,
                details={"runtime": self._runtime_name()},
            )
        availability = probe(self, request)
        if isinstance(availability, RuntimeExecutorAvailability):
            return RuntimeExecutorAvailability(
                availability.available,
                reason=availability.reason,
                details={
                    "reasonKind": (
                        "available" if availability.available else "runtime-unavailable"
                    ),
                    "target": self.target,
                    "runtime": self._runtime_name(),
                    **dict(availability.details),
                },
            )
        if isinstance(availability, bool):
            return RuntimeExecutorAvailability(
                availability,
                reason=(
                    None
                    if availability
                    else f"Native runtime driver is unavailable for {self.target}."
                ),
                details={
                    "reasonKind": (
                        "available" if availability else "runtime-unavailable"
                    ),
                    "target": self.target,
                    "runtime": self._runtime_name(),
                },
            )
        if isinstance(availability, Mapping):
            available = bool(availability.get("available"))
            reason = (
                availability.get("reason")
                if isinstance(availability.get("reason"), str)
                else None
            )
            return RuntimeExecutorAvailability(
                available,
                reason=reason,
                details={
                    "reasonKind": "available" if available else "runtime-unavailable",
                    "target": self.target,
                    "runtime": self._runtime_name(),
                    **{
                        key: value
                        for key, value in availability.items()
                        if key not in {"available", "reason"}
                    },
                },
            )
        raise RuntimeVerificationError(
            "Native runtime availability probe returned invalid data."
        )

    def _artifact_path(self, state: RuntimeExecutionState) -> Path:
        artifact_path = state.plan.artifact_path
        if artifact_path is None:
            raise RuntimeAdapterSetupError(
                "Native runtime adapter requires an artifact path.",
                details={"target": self.target},
            )
        if not artifact_path.exists():
            raise RuntimeAdapterSetupError(
                f"Native runtime artifact does not exist: {artifact_path}",
                details={"target": self.target, "artifactPath": str(artifact_path)},
            )
        if not artifact_path.is_file():
            raise RuntimeAdapterSetupError(
                f"Native runtime artifact is not a file: {artifact_path}",
                details={"target": self.target, "artifactPath": str(artifact_path)},
            )
        return artifact_path

    def _snapshot_artifact(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> _NativeRuntimeArtifactSnapshot:
        try:
            snapshot = _native_runtime_artifact_snapshot(
                state.request.artifact,
                artifact_path,
                temp_dir=temp_dir,
                target=self.target,
                pinned_identity=state.request.artifact_identity,
            )
        except RuntimeAdapterSetupError as exc:
            details = dict(exc.details)
            state.details["artifactIdentityVerification"] = details
            state.record_step(
                "setup",
                "verify-native-runtime-artifact-identity",
                status=RUNTIME_FAILED,
                details=details,
            )
            raise

        details = dict(snapshot.verification)
        state.details["artifactIdentityVerification"] = details
        state.record_step(
            "setup",
            "verify-native-runtime-artifact-identity",
            status=(
                SKIPPED if details["verificationStatus"] == "not-recorded" else PASSED
            ),
            details=details,
        )
        return snapshot

    def _validate_artifact(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> Path:
        if not self.validate:
            state.record_step(
                "validate",
                "validate-native-runtime-artifact",
                status=SKIPPED,
                details={"target": self.target, "reason": "validation-disabled"},
            )
            return artifact_path
        commands = self.validation_commands(state, artifact_path, temp_dir=temp_dir)
        if not commands:
            state.record_step(
                "validate",
                "validate-native-runtime-artifact",
                details={"target": self.target, "commandCount": 0},
            )
            return artifact_path
        produced = [
            command_spec.module_path
            for command_spec in commands
            if command_spec.module_path is not None
        ]
        module_path = produced[-1] if produced else artifact_path
        # Each distinct produced module once, in first-production order.
        produced = list(dict.fromkeys(produced))
        cache_key = None
        if self.validated_modules is not None:
            cache_key = self.validated_modules.key(artifact_path, temp_dir, commands)
            if self.validated_modules.reuse(cache_key, artifact_path, produced):
                for command_spec in commands:
                    state.record_step(
                        "validate",
                        command_spec.action,
                        details={
                            "target": self.target,
                            "returncode": 0,
                            "reusedValidatedModule": cache_key,
                        },
                    )
                return module_path
        module_path = artifact_path
        for command_spec in commands:
            command = tuple(command_spec.command)
            result = self.command_runner(command, input_text=command_spec.input_text)
            command_result = _native_runtime_command_result(command, result)
            if command_spec.module_path is not None:
                module_path = command_spec.module_path
            details = {
                "target": self.target,
                "returncode": command_result["returncode"],
            }
            if command_result["stdout"]:
                details["stdout"] = command_result["stdout"]
            if command_result["stderr"]:
                details["stderr"] = command_result["stderr"]
            status = PASSED if command_result["returncode"] == 0 else RUNTIME_FAILED
            state.record_step(
                "validate",
                command_spec.action,
                status=status,
                details=details,
            )
            if command_result["returncode"] != 0:
                raise RuntimeAdapterValidationError(
                    "Native runtime artifact validation failed.",
                    details={
                        "target": self.target,
                        "command": list(command),
                        **details,
                    },
                )
        if cache_key is not None:
            self.validated_modules.store(cache_key, artifact_path, produced)
        return module_path

    def _load_artifact(self, state: RuntimeExecutionState, module_path: Path) -> Any:
        load = getattr(self.runtime, "load_artifact", None)
        if load is None:
            load = getattr(self.runtime, "load_module", None)
        if not callable(load):
            state.record_step(
                "load",
                "load-native-runtime-artifact",
                details={"target": self.target, "modulePath": str(module_path)},
            )
            return module_path
        try:
            loaded = load(self, state, module_path)
        except RuntimeExecutionError:
            raise
        except Exception as exc:
            raise RuntimeAdapterSetupError(
                f"Native runtime artifact load failed: {exc}",
                details={
                    "target": self.target,
                    "runtime": self._runtime_name(),
                    "modulePath": str(module_path),
                },
            ) from exc
        state.record_step(
            "load",
            "load-native-runtime-artifact",
            details={
                "target": self.target,
                "runtime": self._runtime_name(),
                "modulePath": str(module_path),
            },
        )
        return loaded

    def _prepare_dispatch_request(
        self, state: RuntimeExecutionState, artifact_path: Path, module_path: Path
    ) -> NativeRuntimeDispatchRequest:
        buffers = self._native_buffer_bindings(state)
        constants = self._native_constant_bindings(state)
        dispatch = state.plan.dispatch
        entry_point = dispatch.entry_point if dispatch is not None else None
        execution_config: dict[str, Any] = {}
        if dispatch is not None and isinstance(
            dispatch.metadata.get("executionConfig"), Mapping
        ):
            execution_config.update(dispatch.metadata["executionConfig"])
        for candidate in state.request.adapter_contract.entry_points:
            if entry_point is None or candidate.name == entry_point:
                execution_config.update(candidate.execution_config)
                break
        runtime_artifact = dict(state.request.artifact)
        if state.request.artifact_identity is not None:
            runtime_artifact.update(state.request.artifact_identity.to_json())
        prepared = NativeRuntimeDispatchRequest(
            target=self.target or str(state.request.artifact.get("target") or ""),
            artifact=runtime_artifact,
            artifact_path=artifact_path,
            module_path=module_path,
            loaded_artifact=state.loaded_artifact,
            buffers=buffers,
            constants=constants,
            dispatch=dispatch,
            entry_point=entry_point,
            execution_config=execution_config,
        )
        state.record_step(
            "bind",
            "bind-native-runtime-resources",
            details={
                "target": self.target,
                "bufferCount": len(buffers),
                "constantCount": len(constants),
                "executionConfig": execution_config,
                "outputBufferCount": sum(
                    1
                    for binding in buffers.values()
                    if binding.expected_output is not None
                    or binding.source == "expectedOutput"
                ),
            },
        )
        return prepared

    def _native_buffer_bindings(
        self, state: RuntimeExecutionState
    ) -> dict[str, NativeRuntimeBufferBinding]:
        from .native_runtime_drivers import _snapshot_native_buffer_binding

        bindings: dict[str, NativeRuntimeBufferBinding] = {}
        observed = state.request.observed_inputs
        if (
            not isinstance(observed, tuple)
            or any(not isinstance(name, str) or not name for name in observed)
            or len(set(observed)) != len(observed)
        ):
            raise RuntimeAdapterSetupError(
                "Observed inputs must be unique binding names.",
                details={"reasonKind": "input-observation-invalid"},
            )
        remaining = set(observed)
        for resource in state.plan.resource_bindings:
            binding = resource.binding
            key = _native_resource_key(binding)
            upload_value = resource.initial_value
            if upload_value is None and resource.source != "expectedOutput":
                upload_value = resource.value
            expected_output = resource.expected_output
            if expected_output is None and resource.source == "expectedOutput":
                expected_output = resource.value
            allocation_value = upload_value or expected_output or resource.value
            observe_input = upload_value is not None and upload_value.name in remaining
            if observe_input:
                if binding.access != "read" or expected_output is not None:
                    raise RuntimeAdapterSetupError(
                        "Only read-only inputs can be observed without output permissions.",
                        details={
                            "reasonKind": "input-observation-access",
                            "resource": key,
                        },
                    )
                remaining.remove(upload_value.name)
            bindings[key] = NativeRuntimeBufferBinding(
                name=key,
                binding=replace(binding, metadata=copy.deepcopy(binding.metadata)),
                value=upload_value.values if upload_value is not None else None,
                source=resource.source,
                dtype=allocation_value.dtype if allocation_value is not None else None,
                shape=allocation_value.shape if allocation_value is not None else (),
                metadata=(
                    {
                        **copy.deepcopy(dict(allocation_value.metadata)),
                        "runtimeValueName": allocation_value.name,
                    }
                    if allocation_value is not None
                    else {}
                ),
                expected_output=expected_output,
                allocation=resource.allocation,
                observe_input=observe_input,
                encoding=(
                    allocation_value.encoding if allocation_value is not None else None
                ),
            )
            if self.target in {"metal", "directx", "opengl", "vulkan", "wgsl"}:
                bindings[key] = _snapshot_native_buffer_binding(
                    bindings[key], target=self.target
                )
        if remaining:
            raise RuntimeAdapterSetupError(
                "Observed input names do not identify uploaded resources.",
                details={
                    "reasonKind": "input-observation-missing",
                    "resources": sorted(remaining),
                },
            )
        return bindings

    def _native_constant_bindings(
        self, state: RuntimeExecutionState
    ) -> dict[str, NativeRuntimeConstantBinding]:
        bindings: dict[str, NativeRuntimeConstantBinding] = {}
        for bound_constant in state.plan.constant_bindings:
            key = _native_constant_key(bound_constant.constant)
            if key is None:
                continue
            bindings[key] = NativeRuntimeConstantBinding(
                name=key,
                constant=bound_constant.constant,
                value=bound_constant.value,
                source=bound_constant.source,
                metadata=bound_constant.constant.metadata,
            )
        return bindings

    def _resolve_tool(self, tool: str) -> str | None:
        resolved = self.tool_resolver(tool)
        if resolved is None:
            return None
        return str(resolved)

    def _required_tools_for_request(
        self, request: RuntimeExecutionRequest
    ) -> tuple[str, ...]:
        _ = request
        return self.required_tools

    def _tool_command(self, tool: str) -> str:
        resolved = self._resolve_tool(tool)
        if resolved is None:
            return tool
        return resolved

    def _runtime_name(self) -> str | None:
        if self.runtime is None:
            return None
        return getattr(self.runtime, "name", self.runtime.__class__.__name__)


class DirectXRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Native DirectX parity adapter for generated HLSL compute artifacts."""

    name = "directx-native-runtime"
    target = "directx"
    targets = ("directx",)
    required_tools = ("dxc",)
    supported_platforms = ("win32",)

    def validation_commands(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> tuple[NativeRuntimeValidationCommand, ...]:
        if _native_runtime_artifact_format(state.request) == "DXIL binary":
            return (
                NativeRuntimeValidationCommand(
                    command=(
                        self._tool_command("dxc"),
                        "-dumpbin",
                        str(artifact_path),
                    ),
                    action="inspect-dxil-for-directx-runtime",
                    module_path=artifact_path,
                ),
            )
        entry_point = _native_entry_point_name(state)
        if entry_point is None:
            raise RuntimeAdapterSetupError(
                "DirectX native runtime validation requires an entry point.",
                details={"target": self.target, "artifactPath": str(artifact_path)},
            )
        source = artifact_path.read_text(encoding="utf-8", errors="replace")
        profile = dxc_profile_for_source(_native_hlsl_profile(state), source)
        compiler_arguments = (
            *dxc_compiler_arguments_for_source(source),
            *dxc_specialization_arguments(
                source,
                {
                    binding.constant.constant_id: binding.value
                    for binding in state.plan.constant_bindings
                    if binding.status == "bound"
                },
            ),
        )
        output_path = temp_dir / f"{artifact_path.stem}.dxil"
        return (
            NativeRuntimeValidationCommand(
                command=(
                    self._tool_command("dxc"),
                    "-T",
                    profile,
                    *compiler_arguments,
                    "-E",
                    entry_point,
                    "-Fo",
                    str(output_path),
                    str(artifact_path),
                ),
                action="compile-hlsl-for-directx-runtime",
                module_path=output_path,
            ),
        )


class OpenGLRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Native OpenGL parity adapter for generated GLSL compute artifacts."""

    name = "opengl-native-runtime"
    target = "opengl"
    targets = ("opengl",)
    required_tools = ("glslangValidator",)

    def _required_tools_for_request(
        self, request: RuntimeExecutionRequest
    ) -> tuple[str, ...]:
        if _native_runtime_artifact_format(request) == "SPIR-V binary":
            return tuple(
                tool for tool in self.required_tools if tool != "glslangValidator"
            )
        return super()._required_tools_for_request(request)

    def validation_commands(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> tuple[NativeRuntimeValidationCommand, ...]:
        if _native_runtime_artifact_format(state.request) == "SPIR-V binary":
            return ()
        stage = _native_glsl_stage(state, artifact_path)
        if _opengl_runtime_specialization_bindings(state):
            if stage != "comp":
                raise RuntimeAdapterSetupError(
                    "OpenGL SPIR-V specialization runtime supports compute artifacts only.",
                    details={
                        "target": self.target,
                        "artifactPath": str(artifact_path),
                        "stage": stage,
                        "reasonKind": "specialization-stage-unsupported",
                    },
                )
            entry_point = _native_entry_point_name(state) or "main"
            if entry_point != "main":
                raise RuntimeAdapterSetupError(
                    "OpenGL specialization runtime artifacts must expose their selected entry point as main.",
                    details={
                        "target": self.target,
                        "artifactPath": str(artifact_path),
                        "entryPoint": entry_point,
                        "reasonKind": "specialization-entry-point-unsupported",
                    },
                )
            output_path = temp_dir / f"{artifact_path.stem}.spv"
            return (
                NativeRuntimeValidationCommand(
                    command=(
                        self._tool_command("glslangValidator"),
                        "--target-env",
                        "opengl",
                        "-S",
                        stage,
                        "-e",
                        entry_point,
                        "-o",
                        str(output_path),
                        str(artifact_path),
                    ),
                    action="compile-glsl-to-opengl-spirv-for-runtime",
                    module_path=output_path,
                ),
            )
        return (
            NativeRuntimeValidationCommand(
                command=(
                    self._tool_command("glslangValidator"),
                    "-S",
                    stage,
                    str(artifact_path),
                ),
                action="validate-glsl-for-opengl-runtime",
            ),
        )

    def _prepare_dispatch_request(
        self, state: RuntimeExecutionState, artifact_path: Path, module_path: Path
    ) -> NativeRuntimeDispatchRequest:
        prepared = super()._prepare_dispatch_request(
            state,
            artifact_path,
            module_path,
        )
        specialization_constants = {
            name: binding
            for name, binding in prepared.constants.items()
            if _opengl_runtime_constant_is_specialization(binding.constant)
        }
        uniforms = {
            name: binding
            for name, binding in prepared.constants.items()
            if not _opengl_runtime_constant_is_specialization(binding.constant)
        }
        details = {
            "specializationConstantCount": len(specialization_constants),
            "specializationConstantIds": [
                binding.constant.constant_id
                for _name, binding in sorted(specialization_constants.items())
            ],
            "uniformConstantCount": len(uniforms),
            "uniformConstants": sorted(uniforms),
        }
        state.details["openglRuntimeConstants"] = details
        state.record_step(
            "bind",
            "classify-opengl-runtime-constants",
            details={"target": self.target, **details},
        )
        return prepared


class VulkanRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Native Vulkan parity adapter for generated SPIR-V artifacts."""

    name = "vulkan-native-runtime"
    target = "vulkan"
    targets = ("vulkan",)
    required_tools = ("spirv-val", "spirv-as")

    def validation_commands(
        self,
        state: RuntimeExecutionState,
        artifact_path: Path,
        *,
        temp_dir: Path,
    ) -> tuple[NativeRuntimeValidationCommand, ...]:
        _ = state
        suffix = artifact_path.suffix.lower()
        if suffix == ".spvasm":
            module_path = temp_dir / f"{artifact_path.stem}.spv"
            return (
                NativeRuntimeValidationCommand(
                    command=(
                        self._tool_command("spirv-as"),
                        str(artifact_path),
                        "-o",
                        str(module_path),
                    ),
                    action="assemble-spirv-for-vulkan-runtime",
                    module_path=module_path,
                ),
                NativeRuntimeValidationCommand(
                    command=(self._tool_command("spirv-val"), str(module_path)),
                    action="validate-spirv-for-vulkan-runtime",
                    module_path=module_path,
                ),
            )
        return (
            NativeRuntimeValidationCommand(
                command=(self._tool_command("spirv-val"), str(artifact_path)),
                action="validate-spirv-for-vulkan-runtime",
            ),
        )


class MetalRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Compile an identity-checked Metal snapshot before native buffer execution."""

    name = "metal-native-runtime"
    target = "metal"
    targets = ("metal",)
    required_tools = ("xcrun",)
    supported_platforms = ("darwin",)

    def __init__(
        self, runtime=None, *, timeout_seconds=120, language_version=None, **kwargs
    ):
        from .metal_runtime import MetalComputeRuntime, run_metal_command

        if language_version is not None and (
            not isinstance(language_version, str)
            or re.fullmatch(r"[1-9][0-9]*\.[0-9]+", language_version) is None
        ):
            raise ValueError("Metal language version must be a major.minor string.")
        self.language_version = language_version
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Metal operation timeout must be positive and finite.")
        if runtime is None:
            runtime = MetalComputeRuntime(timeout_seconds=timeout_seconds)
        if kwargs.get("command_runner") is None:

            def runner(command, *, input_text=None):
                return run_metal_command(
                    command, input_text=input_text, timeout_seconds=timeout_seconds
                )

            kwargs["command_runner"] = runner
        super().__init__(runtime=runtime, **kwargs)

    def validation_commands(self, state, artifact_path, *, temp_dir):
        _ = state
        if artifact_path.suffix == ".metallib":
            return ()
        air = temp_dir / "kernel.air"
        library = temp_dir / "kernel.metallib"
        xcrun = self._tool_command("xcrun")
        return (
            NativeRuntimeValidationCommand(
                command=(
                    xcrun,
                    "--sdk",
                    "macosx",
                    "metal",
                    "-Werror",
                    "-fno-fast-math",
                    *(
                        (f"-std=metal{self.language_version}",)
                        if self.language_version is not None
                        else ()
                    ),
                    "-c",
                    str(artifact_path),
                    "-o",
                    str(air),
                ),
                action="compile-metal-for-native-runtime",
                module_path=air,
            ),
            NativeRuntimeValidationCommand(
                command=(
                    xcrun,
                    "--sdk",
                    "macosx",
                    "metallib",
                    str(air),
                    "-o",
                    str(library),
                ),
                action="link-metal-for-native-runtime",
                module_path=library,
            ),
        )


class WebGPURuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Native WebGPU parity adapter for generated WGSL compute artifacts.

    The WebGPU device validates the shader when it creates the pipeline, so no other tool is needed.
    """

    name = "webgpu-native-runtime"
    target = "wgsl"
    targets = ("wgsl",)


class CudaRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Compiles a CUDA artifact to PTX with nvcc, and runs it on an NVIDIA device."""

    name = "cuda-native-runtime"
    target = "cuda"
    targets = ("cuda",)
    required_tools = ("nvcc",)

    def validation_commands(self, state, artifact_path, *, temp_dir):
        _ = state
        module = temp_dir / "kernel.ptx"
        # Relocatable code keeps the names of the global variables, which the host fills.
        options = ("--ptx", "-rdc=true", "-x", "cu")
        return (
            NativeRuntimeValidationCommand(
                command=(
                    self._tool_command("nvcc"),
                    *options,
                    str(artifact_path),
                    "-o",
                    str(module),
                ),
                action="compile-cuda-for-native-runtime",
                module_path=module,
            ),
        )


class HipRuntimeParityAdapter(NativeRuntimeParityAdapter):
    """Compiles a HIP artifact to a code object with hipcc, and runs it on an AMD device.

    ``offload_arch`` names the device to compile for. By default hipcc asks the machine for its own.
    """

    name = "hip-native-runtime"
    target = "hip"
    targets = ("hip",)
    required_tools = ("hipcc",)

    def __init__(self, runtime=None, *, offload_arch="native", **kwargs):
        if re.fullmatch(r"native|gfx[0-9a-f]+(?::\w+[+-])*", offload_arch) is None:
            raise ValueError("offload_arch must be 'native' or a gfx target.")
        self.offload_arch = offload_arch
        super().__init__(runtime=runtime, **kwargs)

    def validation_commands(self, state, artifact_path, *, temp_dir):
        _ = state
        module = temp_dir / "kernel.hsaco"
        return (
            NativeRuntimeValidationCommand(
                command=(
                    self._tool_command("hipcc"),
                    "--genco",
                    f"--offload-arch={self.offload_arch}",
                    "-x",
                    "hip",
                    str(artifact_path),
                    "-o",
                    str(module),
                ),
                action="compile-hip-for-native-runtime",
                module_path=module,
            ),
        )


def native_runtime_parity_adapter(
    target: str,
    runtime: Any | None = None,
    *,
    timeout_seconds: float | None = None,
    **kwargs: Any,
) -> NativeRuntimeParityAdapter:
    """Create a native runtime parity adapter for a supported target.

    ``timeout_seconds`` (120 by default) is the deadline of each operation of the default runtime, which runs Direct3D,
    OpenGL, Vulkan, WebGPU, CUDA and HIP artifacts in a process of their own (:mod:`.isolated_runtime`).
    """

    normalized = _normalize_target(target)
    adapter_classes = {
        "metal": MetalRuntimeParityAdapter,
        "directx": DirectXRuntimeParityAdapter,
        "opengl": OpenGLRuntimeParityAdapter,
        "vulkan": VulkanRuntimeParityAdapter,
        "wgsl": WebGPURuntimeParityAdapter,
        "cuda": CudaRuntimeParityAdapter,
        "hip": HipRuntimeParityAdapter,
    }
    adapter_class = adapter_classes.get(normalized)
    if adapter_class is None:
        raise RuntimeVerificationError(
            f"Native runtime parity adapter is not available for {target}."
        )
    if normalized == "metal":
        if timeout_seconds is not None:
            kwargs["timeout_seconds"] = timeout_seconds
    elif runtime is None:
        from .isolated_runtime import isolated_default_runtime

        runtime = isolated_default_runtime(normalized, timeout_seconds)
    elif timeout_seconds is not None:
        raise ValueError(
            "timeout_seconds is the deadline of the default runtime; wrap a runtime of your own in "
            "IsolatedComputeRuntime."
        )
    if runtime is None and normalized == "wgsl":
        from .webgpu_runtime import WebGPUComputeRuntime

        runtime = WebGPUComputeRuntime()
    return adapter_class(runtime=runtime, **kwargs)


def native_runtime_parity_adapters(
    runtimes: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, NativeRuntimeParityAdapter]:
    """Return native runtime parity adapters keyed by target backend."""

    runtime_by_target = {
        _normalize_target(target): runtime
        for target, runtime in dict(runtimes or {}).items()
        if isinstance(target, str)
    }
    return {
        target: native_runtime_parity_adapter(
            target,
            runtime=runtime_by_target.get(target),
            **kwargs,
        )
        for target in (
            "directx",
            "opengl",
            "vulkan",
            "metal",
            "wgsl",
            "cuda",
            "hip",
        )
    }


class RuntimeParityExecutor(RuntimeExecutionAdapter):
    """Executor wrapper that runs translated artifacts through a target adapter."""

    name = "runtime-parity-executor"

    def __init__(
        self,
        adapter: RuntimeTestAdapterSpec,
        runtime_adapter: Any | None = None,
    ):
        self.adapter = adapter
        self.runtime_adapter = runtime_adapter
        self.name = adapter.adapter_kind or self.name

    @property
    def target(self) -> str | None:
        return self.adapter.target

    @property
    def targets(self) -> tuple[str, ...]:
        values = []
        for value in (
            self.adapter.target,
            self.adapter.executor,
            self.adapter.adapter_id,
        ):
            if isinstance(value, str) and value not in values:
                values.append(value)
        return tuple(values)

    def is_available(
        self, request: RuntimeExecutionRequest
    ) -> RuntimeExecutorAvailability:
        missing = _missing_platform_requirements(self.adapter.platform_requirements)
        if missing["tools"] or missing["environment"]:
            missing_labels = missing["tools"] + missing["environment"]
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "Runtime dependencies are unavailable: " + ", ".join(missing_labels)
                ),
                details={
                    **self._adapter_details(request),
                    "missingTools": missing["tools"],
                    "missingEnvironment": missing["environment"],
                },
            )
        if self.runtime_adapter is None:
            target = self.adapter.target or request.artifact.get("target")
            return RuntimeExecutorAvailability(
                False,
                reason=(
                    "Runtime parity adapter is not implemented for "
                    f"{target or self.adapter.adapter_id}."
                ),
                details=self._adapter_details(request),
            )
        availability = _executor_availability(self.runtime_adapter, request)
        if availability.available:
            return availability
        return RuntimeExecutorAvailability(
            False,
            reason=availability.reason,
            details={
                **self._adapter_details(request),
                **dict(availability.details),
            },
        )

    def dispatch_fixture(self, state: RuntimeExecutionState) -> Any:
        if self.runtime_adapter is None:
            details = self._adapter_details(state.request)
            state.record_step(
                "dispatch",
                "runtime-parity-adapter-gap",
                status=UNAVAILABLE,
                details=details,
            )
            raise RuntimeExecutorUnavailable(
                "Runtime parity adapter is not implemented for "
                f"{details.get('target') or details.get('adapter')}."
            )

        details = self._adapter_details(state.request)
        state.details["runtimeParityAdapter"] = details
        prepared_buffers = self._prepare_buffers(state)
        prepare_details = {
            **details,
            "resourceCount": len(state.resource_values),
        }
        if isinstance(prepared_buffers, Mapping):
            prepare_details["preparedBufferCount"] = len(prepared_buffers)
        state.record_step(
            "prepare",
            "prepare-runtime-buffers",
            details=prepare_details,
        )

        dispatch = getattr(self.runtime_adapter, "dispatch", None)
        if not callable(dispatch):
            raise RuntimeExecutorUnavailable(
                "Runtime parity adapter must expose dispatch(state, buffers)."
            )
        state.record_step(
            "dispatch",
            "dispatch-translated-artifact",
            details=details,
        )
        return dispatch(state, prepared_buffers)

    def collect_outputs(self, state: RuntimeExecutionState) -> Any:
        collect = (
            getattr(self.runtime_adapter, "collect_outputs", None)
            if self.runtime_adapter is not None
            else None
        )
        if not callable(collect):
            return super().collect_outputs(state)
        state.record_step(
            "collect",
            "collect-runtime-outputs",
            details=self._adapter_details(state.request),
        )
        outputs = collect(state, state.outputs)
        return state.outputs if outputs is None else outputs

    def _prepare_buffers(self, state: RuntimeExecutionState) -> Any:
        prepare = (
            getattr(self.runtime_adapter, "prepare_buffers", None)
            if self.runtime_adapter is not None
            else None
        )
        if callable(prepare):
            prepared = prepare(state)
            return state.resource_values if prepared is None else prepared
        return dict(state.resource_values)

    def _adapter_details(self, request: RuntimeExecutionRequest) -> dict[str, Any]:
        runtime_adapter = self.runtime_adapter
        adapter_name = (
            getattr(runtime_adapter, "name", runtime_adapter.__class__.__name__)
            if runtime_adapter is not None
            else None
        )
        return {
            "adapter": self.adapter.adapter_id,
            "adapterKind": self.adapter.adapter_kind,
            "executor": self.adapter.executor,
            "target": self.adapter.target or request.artifact.get("target"),
            "runtimeAdapter": adapter_name,
            "platformRequirements": self.adapter.platform_requirements.to_json(),
        }


def load_runtime_verification_fixtures(
    fixture_path: str | os.PathLike[str],
) -> list[RuntimeFixture]:
    """Load runtime verification fixtures from a JSON or TOML file."""

    path = _filesystem_path_arg(fixture_path, field_name="Runtime fixture path")
    try:
        if path.suffix.lower() == ".toml":
            payload = _load_toml(path)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeVerificationError(
            f"Runtime fixture file could not be read: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeVerificationError(
            f"Runtime fixture file is not valid JSON: {exc}"
        ) from exc
    return parse_runtime_verification_fixtures(payload)


def parse_runtime_verification_fixtures(payload: Any) -> list[RuntimeFixture]:
    """Parse runtime fixtures from a mapping or fixture sequence."""

    if isinstance(payload, Mapping):
        if payload.get("kind") not in (None, RUNTIME_VERIFICATION_FIXTURES_KIND):
            raise RuntimeVerificationError(
                "Runtime fixture document kind must be "
                f"{RUNTIME_VERIFICATION_FIXTURES_KIND}."
            )
        fixtures = payload.get("fixtures")
    else:
        fixtures = payload
    if not isinstance(fixtures, Sequence) or isinstance(
        fixtures, (str, bytes, bytearray)
    ):
        raise RuntimeVerificationError("Runtime fixtures must be a list.")
    return [
        _parse_runtime_fixture(fixture, index=index)
        for index, fixture in enumerate(fixtures)
    ]


def compare_runtime_outputs(
    expected_outputs: Sequence[RuntimeValue | Mapping[str, Any]],
    actual_outputs: Any,
    *,
    default_tolerance: RuntimeTolerance | Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compare executor outputs with fixture expectations.

    For non-bitwise float32 comparisons, canonical JSON-safe tokens ``"nan"``,
    ``"+infinity"``, and ``"-infinity"`` compare against numeric non-finite
    values without entering finite tolerance arithmetic: infinities must match
    sign, and NaN matches by classification only (no payload or signaling
    distinction). Non-finite mismatch values are serialized as those tokens so
    JSON reports remain standards-compliant.
    """

    tolerance = _parse_tolerance(default_tolerance, field_name="defaultTolerance")
    expected = [
        (
            value
            if isinstance(value, RuntimeValue)
            else _parse_runtime_value(value, field_name=f"expectedOutputs[{index}]")
        )
        for index, value in enumerate(expected_outputs)
    ]
    actual_by_name = _runtime_values_by_name(actual_outputs)
    return [
        _compare_runtime_value(
            expected_value,
            actual_by_name.get(expected_value.name),
            default_tolerance=tolerance,
        )
        for expected_value in expected
    ]


def prepare_runtime_execution(
    request: RuntimeExecutionRequest,
) -> RuntimeExecutionPlan:
    """Prepare backend-neutral runtime execution data for one fixture."""

    artifact = request.artifact
    artifact_path = request.artifact_path
    contract = request.adapter_contract
    dispatch = _complete_runtime_dispatch_geometry(contract)
    resource_bindings, resource_diagnostics = _runtime_bound_resources(
        request.fixture, contract, artifact
    )
    constant_bindings, constant_diagnostics = _runtime_bound_constants(
        contract, artifact
    )
    diagnostics = tuple(
        list(request.diagnostics) + resource_diagnostics + constant_diagnostics
    )
    return RuntimeExecutionPlan(
        artifact=artifact,
        artifact_path=artifact_path,
        compile_steps=_runtime_execution_steps_from_artifact(
            artifact,
            artifact_path=artifact_path,
            phase="compile",
            keys=("compileSteps", "compilerRequests", "buildSteps"),
            fallback_action="use-translated-artifact",
        ),
        load_steps=_runtime_execution_steps_from_artifact(
            artifact,
            artifact_path=artifact_path,
            phase="load",
            keys=("loadSteps", "loaderSteps", "runtimeLoadSteps"),
            fallback_action="load-translated-artifact",
        ),
        resource_bindings=resource_bindings,
        constant_bindings=constant_bindings,
        dispatch=dispatch,
        diagnostics=diagnostics,
    )


def verify_runtime_fixtures(
    artifact_report: str | os.PathLike[str] | Mapping[str, Any],
    fixtures: (
        str
        | os.PathLike[str]
        | Mapping[str, Any]
        | Sequence[RuntimeFixture | Mapping[str, Any]]
    ),
    *,
    executors: Mapping[str, Any] | Sequence[Any] | None = None,
    project_root: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run runtime fixtures against translated artifacts and return a JSON report."""

    artifact_payload, artifact_source = _load_artifact_payload(artifact_report)
    runtime_fixtures, fixture_source = _load_fixture_argument(fixtures)
    root_path = _runtime_project_root(
        artifact_payload,
        artifact_source=artifact_source,
        override=project_root,
    )
    executor_registry = _executor_registry(executors)

    results = [
        _verify_runtime_fixture(
            fixture,
            artifact_payload,
            root_path=root_path,
            executors=executor_registry,
        )
        for fixture in runtime_fixtures
    ]
    summary = _runtime_verification_summary(results)
    report = {
        "schemaVersion": RUNTIME_VERIFICATION_SCHEMA_VERSION,
        "kind": RUNTIME_VERIFICATION_REPORT_KIND,
        "generatedAt": int(time.time()),
        "success": summary["failedCount"] == 0,
        "sourceArtifacts": {
            "path": str(artifact_source) if artifact_source is not None else None,
            "kind": artifact_payload.get("kind"),
        },
        "fixtureSource": str(fixture_source) if fixture_source is not None else None,
        "projectRoot": str(root_path) if root_path is not None else None,
        "summary": summary,
        "results": results,
    }
    if output_path is not None:
        write_runtime_verification_report(report, output_path)
    return report


def load_runtime_test_manifest(
    manifest_path: str | os.PathLike[str],
) -> RuntimeTestManifest:
    """Load a project runtime test manifest from JSON or TOML."""

    path = _filesystem_path_arg(manifest_path, field_name="Runtime test manifest path")
    try:
        if path.suffix.lower() == ".toml":
            payload = _load_toml(path)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeVerificationError(
            f"Runtime test manifest could not be read: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeVerificationError(
            f"Runtime test manifest is not valid JSON: {exc}"
        ) from exc
    return parse_runtime_test_manifest(payload)


def parse_runtime_test_manifest(payload: Any) -> RuntimeTestManifest:
    """Parse a project-level manifest that maps fixtures to runtime adapters."""

    if isinstance(payload, RuntimeTestManifest):
        return payload
    if not isinstance(payload, Mapping):
        raise RuntimeVerificationError("Runtime test manifest must be an object.")
    if payload.get("kind") not in (None, RUNTIME_TEST_MANIFEST_KIND):
        raise RuntimeVerificationError(
            "Runtime test manifest kind must be " f"{RUNTIME_TEST_MANIFEST_KIND}."
        )

    adapters = tuple(
        _parse_runtime_test_adapter(adapter, index=index)
        for index, adapter in enumerate(
            _required_sequence(payload.get("adapters", []), field_name="adapters")
        )
    )
    adapter_by_id = {adapter.adapter_id: adapter for adapter in adapters}
    if len(adapter_by_id) != len(adapters):
        raise RuntimeVerificationError("Runtime test adapter ids must be unique.")

    test_payloads = payload.get("tests", payload.get("fixtures", []))
    test_cases = tuple(
        _parse_runtime_test_case(
            test_case,
            index=index,
            adapters=adapter_by_id,
        )
        for index, test_case in enumerate(
            _required_sequence(test_payloads, field_name="tests")
        )
    )
    fixture_ids = [test_case.fixture.id for test_case in test_cases]
    if len(set(fixture_ids)) != len(fixture_ids):
        raise RuntimeVerificationError("Runtime test fixture ids must be unique.")

    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RuntimeVerificationError("metadata must be an object.")
    return RuntimeTestManifest(
        adapters=adapters,
        test_cases=test_cases,
        artifact_manifest=_optional_string(
            payload.get("artifactManifest"),
            field_name="artifactManifest",
        ),
        project_root=_optional_string(
            payload.get("projectRoot"),
            field_name="projectRoot",
        ),
        metadata=dict(metadata),
    )


def default_runtime_test_adapters(
    targets: Sequence[str] | None = None,
) -> tuple[RuntimeTestAdapterSpec, ...]:
    """Return metadata-only runtime probe adapters for known target classes."""

    target_names = (
        sorted(RUNTIME_TEST_DEFAULT_ADAPTERS)
        if targets is None
        else [
            _normalize_target(target)
            for target in targets
            if isinstance(target, str) and target.strip()
        ]
    )
    adapters = [
        _runtime_test_default_adapter(target)
        for target in target_names
        if target in RUNTIME_TEST_DEFAULT_ADAPTERS
    ]
    return tuple(adapters)


def build_runtime_test_manifest(
    artifact_report: str | os.PathLike[str] | Mapping[str, Any],
    fixture_metadata: str | os.PathLike[str] | Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Emit a project runtime test manifest from curated fixture metadata."""

    artifact_payload, artifact_source = _load_artifact_payload(artifact_report)
    metadata_payload, metadata_source = _load_runtime_test_fixture_metadata_argument(
        fixture_metadata
    )
    diagnostics: list[dict[str, Any]] = []
    _runtime_test_fixture_metadata_kind_diagnostics(metadata_payload, diagnostics)

    adapters = _runtime_test_manifest_generator_adapters(
        metadata_payload, diagnostics=diagnostics
    )
    adapter_by_id = {adapter.adapter_id: adapter for adapter in adapters}
    fixture_records = _runtime_test_fixture_metadata_records(
        metadata_payload, diagnostics=diagnostics
    )
    test_cases: list[RuntimeTestCase] = []
    fixture_ids: set[str] = set()
    for index, record in enumerate(fixture_records):
        if not isinstance(record, Mapping):
            diagnostics.append(
                _diagnostic(
                    "error",
                    "project.runtime-test-manifest.fixture-invalid",
                    "Runtime fixture metadata entries must be objects.",
                    fixtureIndex=index,
                )
            )
            continue
        try:
            test_case = _parse_runtime_test_case(
                record,
                index=index,
                adapters=adapter_by_id,
            )
        except RuntimeVerificationError as exc:
            diagnostics.append(
                _diagnostic(
                    "error",
                    "project.runtime-test-manifest.fixture-invalid",
                    str(exc),
                    fixtureIndex=index,
                )
            )
            continue
        if test_case.fixture.id in fixture_ids:
            diagnostics.append(
                _diagnostic(
                    "error",
                    "project.runtime-test-manifest.fixture-duplicate",
                    "Runtime fixture metadata ids must be unique.",
                    fixture=test_case.fixture.id,
                    fixtureIndex=index,
                )
            )
            continue
        fixture_ids.add(test_case.fixture.id)
        diagnostics.extend(
            _runtime_test_manifest_generation_diagnostics(
                test_case,
                artifact_payload,
                fixture_index=index,
            )
        )
        runtime_metadata = _runtime_test_manifest_runtime_metadata(
            test_case, artifact_payload
        )
        diagnostics.extend(
            _runtime_test_manifest_runtime_metadata_diagnostics(
                test_case,
                runtime_metadata,
                fixture_index=index,
            )
        )
        test_case = _runtime_test_case_with_runtime_metadata(
            test_case, runtime_metadata
        )
        test_cases.append(test_case)

    generated_adapters = {adapter.adapter_id: adapter for adapter in adapters}
    for test_case in test_cases:
        target = test_case.fixture.selector.target
        if test_case.adapter is None and target in RUNTIME_TEST_DEFAULT_ADAPTERS:
            adapter = _runtime_test_default_adapter(target)
            generated_adapters.setdefault(adapter.adapter_id, adapter)
    adapter_by_id = generated_adapters
    test_cases = [
        _runtime_test_case_with_adapter(test_case, adapter_by_id)
        for test_case in test_cases
    ]

    artifact_manifest = _runtime_test_manifest_artifact_manifest(
        metadata_payload,
        artifact_source=artifact_source,
        diagnostics=diagnostics,
    )
    project_root_payload = _runtime_test_manifest_project_root(
        metadata_payload,
        artifact_payload,
        override=project_root,
        diagnostics=diagnostics,
    )
    manifest_metadata = _runtime_test_manifest_metadata(
        metadata_payload,
        metadata_source=metadata_source,
        diagnostics=diagnostics,
    )
    diagnostic_counts = _runtime_test_manifest_diagnostic_counts(diagnostics)
    payload: dict[str, Any] = {
        "schemaVersion": RUNTIME_VERIFICATION_SCHEMA_VERSION,
        "kind": RUNTIME_TEST_MANIFEST_KIND,
        "generatedAt": int(time.time()),
        "success": diagnostic_counts["error"] == 0,
        "summary": _runtime_test_manifest_generation_summary(
            fixture_records=fixture_records,
            test_cases=test_cases,
            adapters=tuple(adapter_by_id.values()),
            diagnostics=diagnostics,
        ),
        "adapters": [
            adapter.to_json()
            for adapter in sorted(
                adapter_by_id.values(), key=lambda adapter: adapter.adapter_id
            )
        ],
        "tests": [test_case.to_json() for test_case in test_cases],
        "diagnosticCounts": diagnostic_counts,
        "diagnostics": diagnostics,
    }
    if artifact_manifest is not None:
        payload["artifactManifest"] = artifact_manifest
    if project_root_payload is not None:
        payload["projectRoot"] = project_root_payload
    if manifest_metadata:
        payload["metadata"] = manifest_metadata
    return payload


def plan_runtime_test_manifest(
    artifact_report: str | os.PathLike[str] | Mapping[str, Any],
    manifest: (
        str | os.PathLike[str] | Mapping[str, Any] | RuntimeTestManifest | None
    ) = None,
    *,
    project_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Plan project runtime tests without requiring native runtime execution."""

    runtime_manifest, manifest_source = _load_runtime_test_manifest_argument(
        artifact_report if manifest is None else manifest
    )
    artifact_input = (
        _runtime_test_manifest_artifact_input(runtime_manifest, manifest_source)
        if manifest is None
        else artifact_report
    )
    artifact_payload, artifact_source = _load_artifact_payload(artifact_input)
    root_path = _runtime_project_root(
        artifact_payload,
        artifact_source=artifact_source,
        override=project_root or runtime_manifest.project_root,
    )
    adapters = _runtime_test_adapters(runtime_manifest, artifact_payload)
    adapter_by_id = {adapter.adapter_id: adapter for adapter in adapters}
    test_cases = [
        _runtime_test_case_with_adapter(test_case, adapter_by_id)
        for test_case in runtime_manifest.test_cases
    ]
    cases = [
        _runtime_test_plan_case(
            test_case,
            artifact_payload,
            root_path=root_path,
            adapter_by_id=adapter_by_id,
        )
        for test_case in test_cases
    ]
    summary = _runtime_test_summary(cases)
    return {
        "schemaVersion": RUNTIME_VERIFICATION_SCHEMA_VERSION,
        "kind": RUNTIME_TEST_PLAN_KIND,
        "generatedAt": int(time.time()),
        "success": summary["failedCount"] == 0,
        "sourceArtifacts": {
            "path": str(artifact_source) if artifact_source is not None else None,
            "kind": artifact_payload.get("kind"),
        },
        "sourceManifest": str(manifest_source) if manifest_source is not None else None,
        "projectRoot": str(root_path) if root_path is not None else None,
        "summary": summary,
        "adapters": [adapter.to_json() for adapter in adapters],
        "testCases": cases,
    }


def verify_runtime_test_manifest(
    artifact_report: str | os.PathLike[str] | Mapping[str, Any],
    manifest: (
        str | os.PathLike[str] | Mapping[str, Any] | RuntimeTestManifest | None
    ) = None,
    *,
    executors: Mapping[str, Any] | Sequence[Any] | None = None,
    project_root: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run or skip project runtime tests from a backend-agnostic manifest."""

    runtime_manifest, manifest_source = _load_runtime_test_manifest_argument(
        artifact_report if manifest is None else manifest
    )
    artifact_input = (
        _runtime_test_manifest_artifact_input(runtime_manifest, manifest_source)
        if manifest is None
        else artifact_report
    )
    artifact_payload, artifact_source = _load_artifact_payload(artifact_input)
    root_path = _runtime_project_root(
        artifact_payload,
        artifact_source=artifact_source,
        override=project_root or runtime_manifest.project_root,
    )
    adapters = _runtime_test_adapters(runtime_manifest, artifact_payload)
    adapter_by_id = {adapter.adapter_id: adapter for adapter in adapters}
    test_cases = [
        _runtime_test_case_with_adapter(test_case, adapter_by_id)
        for test_case in runtime_manifest.test_cases
    ]
    plan_cases = [
        _runtime_test_plan_case(
            test_case,
            artifact_payload,
            root_path=root_path,
            adapter_by_id=adapter_by_id,
        )
        for test_case in test_cases
    ]
    preplanned_results = {
        plan_case["fixture"]: _runtime_test_planned_result(test_case, plan_case)
        for test_case, plan_case in zip(test_cases, plan_cases)
        if plan_case["status"] in {SKIPPED, TRANSLATION_FAILED, RUNTIME_FAILED}
    }
    runnable = [
        test_case.fixture
        for test_case, plan_case in zip(test_cases, plan_cases)
        if plan_case["fixture"] not in preplanned_results
    ]
    executor_registry = _runtime_test_executor_registry(adapters, executors)
    run_results: dict[str, dict[str, Any]] = {}
    if runnable:
        run_report = verify_runtime_fixtures(
            artifact_payload,
            runnable,
            executors=executor_registry,
            project_root=root_path,
        )
        run_results = {
            result["fixture"]: result
            for result in run_report.get("results", [])
            if isinstance(result, Mapping)
        }
    results = [
        preplanned_results.get(test_case.fixture.id)
        or run_results.get(test_case.fixture.id)
        or _runtime_test_missing_result(test_case)
        for test_case in test_cases
    ]
    summary = _runtime_verification_summary(results)
    report = {
        "schemaVersion": RUNTIME_VERIFICATION_SCHEMA_VERSION,
        "kind": RUNTIME_TEST_REPORT_KIND,
        "generatedAt": int(time.time()),
        "success": summary["failedCount"] == 0,
        "sourceArtifacts": {
            "path": str(artifact_source) if artifact_source is not None else None,
            "kind": artifact_payload.get("kind"),
        },
        "sourceManifest": str(manifest_source) if manifest_source is not None else None,
        "projectRoot": str(root_path) if root_path is not None else None,
        "summary": summary,
        "runtimeTestPlan": {
            "kind": RUNTIME_TEST_PLAN_KIND,
            "summary": _runtime_test_summary(plan_cases),
            "adapters": [adapter.to_json() for adapter in adapters],
            "testCases": plan_cases,
        },
        "results": results,
    }
    if output_path is not None:
        write_runtime_test_report(report, output_path)
    return report


def write_runtime_verification_report(
    report: Mapping[str, Any], output_path: str | os.PathLike[str]
) -> None:
    """Write a runtime verification report as deterministic JSON."""

    path = _filesystem_path_arg(
        output_path, field_name="Runtime verification output path"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_runtime_test_report(
    report: Mapping[str, Any], output_path: str | os.PathLike[str]
) -> None:
    """Write a project runtime test report as deterministic JSON."""

    path = _filesystem_path_arg(
        output_path, field_name="Runtime test report output path"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_runtime_test_manifest_argument(
    manifest: str | os.PathLike[str] | Mapping[str, Any] | RuntimeTestManifest,
) -> tuple[RuntimeTestManifest, Path | None]:
    if isinstance(manifest, RuntimeTestManifest):
        return manifest, None
    if isinstance(manifest, (str, os.PathLike)):
        path = _filesystem_path_arg(manifest, field_name="Runtime test manifest path")
        return load_runtime_test_manifest(path), path
    if isinstance(manifest, Mapping):
        return parse_runtime_test_manifest(manifest), None
    raise RuntimeVerificationError(
        "Runtime test manifest must be a manifest path or object."
    )


def _load_runtime_test_fixture_metadata_argument(
    metadata: str | os.PathLike[str] | Mapping[str, Any],
) -> tuple[Mapping[str, Any], Path | None]:
    if isinstance(metadata, Mapping):
        return metadata, None
    path = _filesystem_path_arg(metadata, field_name="Runtime fixture metadata path")
    try:
        if path.suffix.lower() == ".toml":
            payload = _load_toml(path)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeVerificationError(
            f"Runtime fixture metadata could not be read: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeVerificationError(
            f"Runtime fixture metadata is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise RuntimeVerificationError(
            "Runtime fixture metadata must be a JSON object."
        )
    return payload, path


def _runtime_test_fixture_metadata_kind_diagnostics(
    payload: Mapping[str, Any], diagnostics: list[dict[str, Any]]
) -> None:
    kind = payload.get("kind")
    if kind in (None, RUNTIME_TEST_FIXTURE_METADATA_KIND):
        return
    diagnostics.append(
        _diagnostic(
            "error",
            "project.runtime-test-manifest.fixture-metadata-kind-invalid",
            "Runtime fixture metadata kind must be "
            f"{RUNTIME_TEST_FIXTURE_METADATA_KIND}.",
            kind=kind,
        )
    )


def _runtime_test_manifest_generator_adapters(
    payload: Mapping[str, Any], *, diagnostics: list[dict[str, Any]]
) -> tuple[RuntimeTestAdapterSpec, ...]:
    adapter_records = payload.get("adapters", [])
    if not isinstance(adapter_records, Sequence) or isinstance(
        adapter_records, (str, bytes, bytearray)
    ):
        diagnostics.append(
            _diagnostic(
                "error",
                "project.runtime-test-manifest.adapters-invalid",
                "Runtime fixture metadata adapters must be a list.",
            )
        )
        return ()

    adapters: list[RuntimeTestAdapterSpec] = []
    adapter_ids: set[str] = set()
    for index, adapter_record in enumerate(adapter_records):
        try:
            adapter = _parse_runtime_test_adapter(adapter_record, index=index)
        except RuntimeVerificationError as exc:
            diagnostics.append(
                _diagnostic(
                    "error",
                    "project.runtime-test-manifest.adapter-invalid",
                    str(exc),
                    adapterIndex=index,
                )
            )
            continue
        if adapter.adapter_id in adapter_ids:
            diagnostics.append(
                _diagnostic(
                    "error",
                    "project.runtime-test-manifest.adapter-duplicate",
                    "Runtime fixture metadata adapter ids must be unique.",
                    adapter=adapter.adapter_id,
                    adapterIndex=index,
                )
            )
            continue
        adapter_ids.add(adapter.adapter_id)
        adapters.append(adapter)
    return tuple(adapters)


def _runtime_test_fixture_metadata_records(
    payload: Mapping[str, Any], *, diagnostics: list[dict[str, Any]]
) -> Sequence[Any]:
    records = payload.get("fixtures", payload.get("tests", []))
    if isinstance(records, Sequence) and not isinstance(
        records, (str, bytes, bytearray)
    ):
        return records
    diagnostics.append(
        _diagnostic(
            "error",
            "project.runtime-test-manifest.fixtures-invalid",
            "Runtime fixture metadata fixtures must be a list.",
        )
    )
    return ()


def _runtime_test_manifest_generation_diagnostics(
    test_case: RuntimeTestCase,
    artifact_payload: Mapping[str, Any],
    *,
    fixture_index: int,
) -> list[dict[str, Any]]:
    fixture = test_case.fixture
    diagnostics: list[dict[str, Any]] = []
    if not fixture.inputs:
        diagnostics.append(
            _diagnostic(
                "warning",
                "project.runtime-test-manifest.fixture-inputs-missing",
                "Runtime fixture metadata does not provide deterministic inputs.",
                fixture=fixture.id,
                fixtureIndex=fixture_index,
            )
        )
    if not fixture.expected_outputs:
        diagnostics.append(
            _diagnostic(
                "error",
                "project.runtime-test-manifest.fixture-expected-outputs-missing",
                "Runtime fixture metadata must provide expected outputs.",
                fixture=fixture.id,
                fixtureIndex=fixture_index,
            )
        )

    selected = _select_runtime_artifact(artifact_payload, fixture.selector)
    if selected["status"] != PASSED:
        diagnostics.extend(
            _runtime_test_manifest_artifact_diagnostics(
                selected,
                fixture=fixture,
                fixture_index=fixture_index,
            )
        )
        return diagnostics

    artifact = selected["artifact"]
    contract, scope_diagnostics = _runtime_adapter_contract_with_diagnostics(
        fixture, artifact
    )
    diagnostics.extend(scope_diagnostics)
    diagnostics.extend(
        _runtime_test_manifest_contract_diagnostics(
            fixture,
            artifact,
            contract,
            fixture_index=fixture_index,
        )
    )
    return diagnostics


def _runtime_test_manifest_artifact_diagnostics(
    selected: Mapping[str, Any],
    *,
    fixture: RuntimeFixture,
    fixture_index: int,
) -> list[dict[str, Any]]:
    code_by_status = {
        "project.runtime-verification.artifact-ambiguous": (
            "project.runtime-test-manifest.artifact-ambiguous"
        ),
        "project.runtime-verification.artifact-missing": (
            "project.runtime-test-manifest.artifact-missing"
        ),
        "project.runtime-verification.translation-failed": (
            "project.runtime-test-manifest.translation-failed"
        ),
    }
    diagnostics: list[dict[str, Any]] = []
    for diagnostic in selected.get("diagnostics", []):
        if not isinstance(diagnostic, Mapping):
            continue
        code = code_by_status.get(
            str(diagnostic.get("code", "")),
            "project.runtime-test-manifest.artifact-unresolved",
        )
        diagnostics.append(
            _diagnostic(
                "error",
                code,
                str(
                    diagnostic.get("message")
                    or "Runtime fixture metadata could not select one artifact."
                ),
                fixture=fixture.id,
                fixtureIndex=fixture_index,
                selector=fixture.selector.to_json(),
            )
        )
    if diagnostics:
        return diagnostics
    return [
        _diagnostic(
            "error",
            "project.runtime-test-manifest.artifact-unresolved",
            "Runtime fixture metadata could not select one artifact.",
            fixture=fixture.id,
            fixtureIndex=fixture_index,
            selector=fixture.selector.to_json(),
        )
    ]


def _runtime_metadata_status_value(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "not-recorded"


def _runtime_metadata_overall_status(fields: Mapping[str, str]) -> str:
    if not fields:
        return "not-recorded"
    if any(value in RUNTIME_METADATA_INCOMPLETE_STATUSES for value in fields.values()):
        return "incomplete"
    if all(value in RUNTIME_METADATA_READY_STATUSES for value in fields.values()):
        return "ready"
    return "incomplete"


def _runtime_metadata_missing_fields(fields: Mapping[str, str]) -> dict[str, str]:
    return {
        field_name: status
        for field_name, status in fields.items()
        if status not in RUNTIME_METADATA_READY_STATUSES
    }


def _runtime_test_manifest_sequence_field_status(value: Any) -> str:
    if _runtime_record_sequence(value):
        return "available"
    return "unavailable"


def _runtime_test_manifest_derived_runtime_metadata_fields(
    artifact: Mapping[str, Any],
    contract: RuntimeAdapterContract,
) -> dict[str, str]:
    fields = {
        "entryPoints": "available" if contract.entry_points else "unavailable",
        "resourceBindings": (
            "available" if contract.resource_bindings else "unavailable"
        ),
        "dispatch": (
            "available"
            if _complete_runtime_dispatch_geometry(contract) is not None
            else "unavailable"
        ),
    }
    if "hostInterface" in artifact:
        fields["hostInterface"] = (
            "available"
            if isinstance(artifact.get("hostInterface"), Mapping)
            else "unavailable"
        )
    if "parameterBlocks" in artifact:
        fields["parameterBlocks"] = _runtime_test_manifest_sequence_field_status(
            artifact.get("parameterBlocks")
        )
    return fields


def _runtime_test_manifest_runtime_metadata(
    test_case: RuntimeTestCase,
    artifact_payload: Mapping[str, Any],
) -> dict[str, Any]:
    selected = _select_runtime_artifact(artifact_payload, test_case.fixture.selector)
    if selected["status"] != PASSED:
        payload = {
            "status": "unresolved",
            "source": "artifact-selection",
            "artifactStatus": selected.get("status"),
            "selector": test_case.fixture.selector.to_json(),
        }
        artifact = selected.get("artifact")
        artifact_payload = _artifact_result_payload(artifact)
        if artifact_payload is not None:
            payload["artifact"] = artifact_payload
        return payload

    artifact = selected["artifact"]
    contract = _runtime_adapter_contract(test_case.fixture, artifact)
    runtime_data_status = artifact.get("runtimeDataStatus")
    if isinstance(runtime_data_status, Mapping):
        source = "artifact.runtimeDataStatus"
        fields = {
            str(field_name): _runtime_metadata_status_value(status)
            for field_name, status in runtime_data_status.items()
        }
    else:
        source = "derived-runtime-adapter-contract"
        fields = _runtime_test_manifest_derived_runtime_metadata_fields(
            artifact, contract
        )
    missing = _runtime_metadata_missing_fields(fields)
    payload = {
        "status": _runtime_metadata_overall_status(fields),
        "source": source,
        "fields": fields,
        "artifact": _artifact_result_payload(artifact),
    }
    if missing:
        payload["missingFields"] = missing
    return payload


def _runtime_test_manifest_runtime_metadata_diagnostics(
    test_case: RuntimeTestCase,
    runtime_metadata: Mapping[str, Any],
    *,
    fixture_index: int,
) -> list[dict[str, Any]]:
    if runtime_metadata.get("status") != "incomplete":
        return []
    missing_fields = runtime_metadata.get("missingFields")
    return [
        _diagnostic(
            "warning",
            "project.runtime-test-manifest.runtime-metadata-incomplete",
            "Selected artifact runtime metadata is incomplete; downstream "
            "runtime adapters may require fixture overrides before execution.",
            fixture=test_case.fixture.id,
            fixtureIndex=fixture_index,
            artifact=runtime_metadata.get("artifact"),
            missingFields=(
                dict(missing_fields) if isinstance(missing_fields, Mapping) else {}
            ),
        )
    ]


def _runtime_test_case_with_runtime_metadata(
    test_case: RuntimeTestCase,
    runtime_metadata: Mapping[str, Any],
) -> RuntimeTestCase:
    metadata = dict(test_case.metadata)
    metadata["runtimeMetadata"] = dict(runtime_metadata)
    return replace(test_case, metadata=metadata)


def _runtime_test_manifest_contract_diagnostics(
    fixture: RuntimeFixture,
    artifact: Mapping[str, Any],
    contract: RuntimeAdapterContract,
    *,
    fixture_index: int,
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    if not contract.entry_points:
        diagnostics.append(
            _diagnostic(
                "warning",
                "project.runtime-test-manifest.entry-points-unavailable",
                "Runtime fixture metadata and selected artifact do not provide "
                "entry point metadata.",
                fixture=fixture.id,
                fixtureIndex=fixture_index,
                artifact=_artifact_result_payload(artifact),
            )
        )
    if not contract.resource_bindings and not _runtime_contract_scope_is_ambiguous(
        contract, "resourceBindings"
    ):
        diagnostics.append(
            _diagnostic(
                "warning",
                "project.runtime-test-manifest.resource-bindings-unavailable",
                "Runtime fixture metadata and selected artifact do not provide "
                "resource binding metadata.",
                fixture=fixture.id,
                fixtureIndex=fixture_index,
                artifact=_artifact_result_payload(artifact),
            )
        )
    if _complete_runtime_dispatch_geometry(contract) is None:
        diagnostics.append(
            _diagnostic(
                "warning",
                "project.runtime-test-manifest.dispatch-unavailable",
                "Runtime fixture metadata and selected artifact do not provide "
                "dispatch geometry.",
                fixture=fixture.id,
                fixtureIndex=fixture_index,
                artifact=_artifact_result_payload(artifact),
            )
        )
    return diagnostics


def _runtime_contract_scope_is_ambiguous(
    contract: RuntimeAdapterContract, field_name: str
) -> bool:
    scope = contract.metadata.get("entryPointScope")
    if not isinstance(scope, Mapping):
        return False
    counts = scope.get("ambiguousCounts")
    if not isinstance(counts, Mapping):
        return False
    count = counts.get(field_name)
    return isinstance(count, int) and not isinstance(count, bool) and count > 0


def _runtime_test_manifest_artifact_manifest(
    payload: Mapping[str, Any],
    *,
    artifact_source: Path | None,
    diagnostics: list[dict[str, Any]],
) -> str | None:
    manifest = payload.get("artifactManifest", payload.get("artifactReport"))
    if manifest is None:
        return str(artifact_source) if artifact_source is not None else None
    if isinstance(manifest, str) and manifest.strip():
        return manifest
    diagnostics.append(
        _diagnostic(
            "error",
            "project.runtime-test-manifest.artifact-manifest-invalid",
            "Runtime fixture metadata artifactManifest must be a non-empty string.",
        )
    )
    return str(artifact_source) if artifact_source is not None else None


def _runtime_test_manifest_project_root(
    metadata_payload: Mapping[str, Any],
    artifact_payload: Mapping[str, Any],
    *,
    override: str | os.PathLike[str] | None,
    diagnostics: list[dict[str, Any]],
) -> str | None:
    if override is not None:
        return str(_filesystem_path_arg(override, field_name="Project root"))
    root = metadata_payload.get("projectRoot")
    if root is not None:
        if isinstance(root, str) and root.strip():
            return root
        diagnostics.append(
            _diagnostic(
                "error",
                "project.runtime-test-manifest.project-root-invalid",
                "Runtime fixture metadata projectRoot must be a non-empty string.",
            )
        )
    project = artifact_payload.get("project")
    if isinstance(project, Mapping):
        artifact_root = project.get("root")
        if isinstance(artifact_root, str) and artifact_root.strip():
            return artifact_root
    return None


def _runtime_test_manifest_metadata(
    payload: Mapping[str, Any],
    *,
    metadata_source: Path | None,
    diagnostics: list[dict[str, Any]],
) -> dict[str, Any]:
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        diagnostics.append(
            _diagnostic(
                "error",
                "project.runtime-test-manifest.metadata-invalid",
                "Runtime fixture metadata metadata must be an object.",
            )
        )
        metadata = {}
    result = dict(metadata)
    result["fixtureMetadataKind"] = RUNTIME_TEST_FIXTURE_METADATA_KIND
    if metadata_source is not None:
        result["sourceFixtureMetadata"] = str(metadata_source)
    return result


def _runtime_test_manifest_diagnostic_counts(
    diagnostics: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    counts = {"note": 0, "warning": 0, "error": 0}
    for diagnostic in diagnostics:
        severity = diagnostic.get("severity")
        if severity in counts:
            counts[str(severity)] += 1
    return counts


def _runtime_test_manifest_generation_summary(
    *,
    fixture_records: Sequence[Any],
    test_cases: Sequence[RuntimeTestCase],
    adapters: Sequence[RuntimeTestAdapterSpec],
    diagnostics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    diagnostic_counts = _runtime_test_manifest_diagnostic_counts(diagnostics)
    targets = [
        test_case.fixture.selector.target
        for test_case in test_cases
        if test_case.fixture.selector.target is not None
    ]
    return {
        "fixtureMetadataCount": len(fixture_records),
        "testCount": len(test_cases),
        "adapterCount": len(adapters),
        "targetCount": len(set(targets)),
        "testsByTarget": dict(sorted(Counter(targets).items())),
        "runtimeMetadataStatusCounts": (
            _runtime_test_manifest_runtime_metadata_status_counts(test_cases)
        ),
        "diagnosticCount": len(diagnostics),
        "diagnosticCounts": diagnostic_counts,
    }


def _runtime_test_manifest_runtime_metadata_status_counts(
    test_cases: Sequence[RuntimeTestCase],
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for test_case in test_cases:
        runtime_metadata = test_case.metadata.get("runtimeMetadata")
        status = (
            runtime_metadata.get("status")
            if isinstance(runtime_metadata, Mapping)
            else None
        )
        counts[_runtime_metadata_status_value(status)] += 1
    return dict(sorted(counts.items()))


def _runtime_test_manifest_artifact_input(
    manifest: RuntimeTestManifest, manifest_source: Path | None
) -> str | os.PathLike[str]:
    if manifest.artifact_manifest is None:
        raise RuntimeVerificationError(
            "Runtime test manifest must include artifactManifest when no "
            "artifact report argument is provided."
        )
    artifact_path = Path(manifest.artifact_manifest)
    if not artifact_path.is_absolute() and manifest_source is not None:
        artifact_path = manifest_source.parent / artifact_path
    return artifact_path


def _parse_runtime_test_adapter(value: Any, *, index: int) -> RuntimeTestAdapterSpec:
    if isinstance(value, RuntimeTestAdapterSpec):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"adapters[{index}] must be an object.")
    adapter_id = _required_string(value.get("id"), field_name=f"adapters[{index}].id")
    target = _optional_string(
        value.get("target"), field_name=f"adapters[{index}].target"
    )
    normalized_target = _normalize_target(target) if target is not None else None
    default_adapter = (
        _runtime_test_default_adapter(normalized_target)
        if normalized_target in RUNTIME_TEST_DEFAULT_ADAPTERS
        else None
    )
    platform_requirements = _parse_runtime_platform_requirements(
        value.get("platformRequirements", value),
        field_name=f"adapters[{index}].platformRequirements",
        defaults=(
            default_adapter.platform_requirements
            if default_adapter is not None
            else RuntimePlatformRequirements()
        ),
    )
    metadata = value.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RuntimeVerificationError(f"adapters[{index}].metadata must be an object.")
    return RuntimeTestAdapterSpec(
        adapter_id=adapter_id,
        target=normalized_target,
        executor=_optional_string(
            value.get("executor"), field_name=f"adapters[{index}].executor"
        )
        or normalized_target
        or adapter_id,
        adapter_kind=(
            _optional_string(
                value.get("adapterKind"), field_name=f"adapters[{index}].adapterKind"
            )
            or (default_adapter.adapter_kind if default_adapter is not None else None)
        ),
        platform_requirements=platform_requirements,
        metadata=dict(metadata),
    )


def _parse_runtime_test_case(
    value: Any,
    *,
    index: int,
    adapters: Mapping[str, RuntimeTestAdapterSpec],
) -> RuntimeTestCase:
    if isinstance(value, RuntimeTestCase):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"tests[{index}] must be an object.")
    adapter_id = _optional_string(
        value.get("adapter", value.get("adapterId")),
        field_name=f"tests[{index}].adapter",
    )
    adapter = adapters.get(adapter_id) if adapter_id is not None else None
    if adapter_id is not None and adapter is None:
        raise RuntimeVerificationError(
            f"tests[{index}].adapter references unknown adapter {adapter_id}."
        )
    fixture_payload = _runtime_test_fixture_payload(value)
    if adapter is not None and "executor" not in fixture_payload:
        fixture_payload["executor"] = adapter.executor or adapter.adapter_id
    fixture = _parse_runtime_fixture(fixture_payload, index=index)
    platform_requirements = _parse_runtime_platform_requirements(
        value.get("platformRequirements", {}),
        field_name=f"tests[{index}].platformRequirements",
        defaults=(
            adapter.platform_requirements
            if adapter is not None
            else RuntimePlatformRequirements()
        ),
    )
    metadata = value.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RuntimeVerificationError(f"tests[{index}].metadata must be an object.")
    return RuntimeTestCase(
        fixture=fixture,
        adapter=adapter_id,
        platform_requirements=platform_requirements,
        metadata=dict(metadata),
    )


def _runtime_test_fixture_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    fixture_record = value.get("fixture")
    if fixture_record is not None:
        if not isinstance(fixture_record, Mapping):
            raise RuntimeVerificationError("Runtime test fixture must be an object.")
        payload = dict(fixture_record)
    else:
        payload = dict(value)
    if "artifact" in value and not any(
        key in payload for key in ("selector", "artifactSelector", "artifact")
    ):
        payload["selector"] = value["artifact"]
    return payload


def _parse_runtime_platform_requirements(
    value: Any,
    *,
    field_name: str,
    defaults: RuntimePlatformRequirements | None = None,
) -> RuntimePlatformRequirements:
    defaults = defaults or RuntimePlatformRequirements()
    if value is None:
        value = {}
    if isinstance(value, RuntimePlatformRequirements):
        return _merge_runtime_platform_requirements(defaults, value)
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    platform_class = _optional_string(
        value.get("platformClass", value.get("platform")),
        field_name=f"{field_name}.platformClass",
    )
    requirements = RuntimePlatformRequirements(
        platform_class=platform_class or defaults.platform_class,
        required_tools=_merge_string_tuples(
            defaults.required_tools,
            _string_tuple(
                value.get("requiredTools", value.get("tools", ())),
                field_name=f"{field_name}.requiredTools",
            ),
        ),
        required_environment=_merge_string_tuples(
            defaults.required_environment,
            _string_tuple(
                value.get(
                    "requiredEnvironment",
                    value.get("environment", value.get("env", ())),
                ),
                field_name=f"{field_name}.requiredEnvironment",
            ),
        ),
        runtimes=_merge_string_tuples(
            defaults.runtimes,
            _string_tuple(
                value.get("runtimes", value.get("runtime", ())),
                field_name=f"{field_name}.runtimes",
            ),
        ),
        metadata={
            **dict(defaults.metadata),
            **(
                dict(value.get("metadata"))
                if isinstance(value.get("metadata"), Mapping)
                else {}
            ),
        },
    )
    return requirements


def _string_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (_required_string(value, field_name=field_name),)
    items = _required_sequence(value, field_name=field_name)
    result = []
    for index, item in enumerate(items):
        result.append(_required_string(item, field_name=f"{field_name}[{index}]"))
    return tuple(result)


def _merge_string_tuples(
    base: Sequence[str], override: Sequence[str]
) -> tuple[str, ...]:
    result: list[str] = []
    for value in tuple(base) + tuple(override):
        if value not in result:
            result.append(value)
    return tuple(result)


def _merge_runtime_platform_requirements(
    base: RuntimePlatformRequirements, override: RuntimePlatformRequirements
) -> RuntimePlatformRequirements:
    return RuntimePlatformRequirements(
        platform_class=override.platform_class or base.platform_class,
        required_tools=_merge_string_tuples(
            base.required_tools, override.required_tools
        ),
        required_environment=_merge_string_tuples(
            base.required_environment, override.required_environment
        ),
        runtimes=_merge_string_tuples(base.runtimes, override.runtimes),
        metadata={**dict(base.metadata), **dict(override.metadata)},
    )


def _runtime_test_default_adapter(target: str) -> RuntimeTestAdapterSpec:
    entry = RUNTIME_TEST_DEFAULT_ADAPTERS[target]
    return RuntimeTestAdapterSpec(
        adapter_id=f"{target}-runtime-probe",
        target=target,
        executor=target,
        adapter_kind=str(entry["adapterKind"]),
        platform_requirements=RuntimePlatformRequirements(
            platform_class=str(entry["platformClass"]),
            required_tools=tuple(str(tool) for tool in entry["requiredTools"]),
            metadata={"source": "default-runtime-test-adapter"},
        ),
    )


def _runtime_test_adapters(
    manifest: RuntimeTestManifest, artifact_payload: Mapping[str, Any]
) -> tuple[RuntimeTestAdapterSpec, ...]:
    _ = artifact_payload
    adapters = {adapter.adapter_id: adapter for adapter in manifest.adapters}
    targets = {
        test_case.fixture.selector.target
        for test_case in manifest.test_cases
        if test_case.adapter is None
        if test_case.fixture.selector.target is not None
    }
    for target in sorted(targets):
        if target in RUNTIME_TEST_DEFAULT_ADAPTERS:
            default_adapter = _runtime_test_default_adapter(target)
            adapters.setdefault(default_adapter.adapter_id, default_adapter)
    return tuple(adapters.values())


def _runtime_test_case_with_adapter(
    test_case: RuntimeTestCase,
    adapter_by_id: Mapping[str, RuntimeTestAdapterSpec],
) -> RuntimeTestCase:
    if test_case.adapter is not None:
        return test_case
    target = test_case.fixture.selector.target
    if target is None:
        return test_case
    default_id = f"{target}-runtime-probe"
    adapter = adapter_by_id.get(default_id)
    if adapter is None:
        return test_case
    fixture = test_case.fixture
    if fixture.executor is None:
        fixture = replace(fixture, executor=adapter.executor or adapter.adapter_id)
    return RuntimeTestCase(
        fixture=fixture,
        adapter=adapter.adapter_id,
        platform_requirements=_merge_runtime_platform_requirements(
            adapter.platform_requirements,
            test_case.platform_requirements,
        ),
        metadata=test_case.metadata,
    )


def _runtime_test_plan_case(
    test_case: RuntimeTestCase,
    artifact_payload: Mapping[str, Any],
    *,
    root_path: Path | None,
    adapter_by_id: Mapping[str, RuntimeTestAdapterSpec],
) -> dict[str, Any]:
    selected = _select_runtime_artifact(artifact_payload, test_case.fixture.selector)
    adapter = (
        adapter_by_id.get(test_case.adapter) if test_case.adapter is not None else None
    )
    case_payload = {
        "fixture": test_case.fixture.id,
        "selector": test_case.fixture.selector.to_json(),
        "adapter": adapter.to_json() if adapter is not None else None,
        "platformRequirements": test_case.platform_requirements.to_json(),
        "status": "planned",
        "diagnostics": [],
    }
    if test_case.fixture.entry_point is not None:
        case_payload["entryPoint"] = test_case.fixture.entry_point
    if selected["status"] != PASSED:
        case_payload.update(
            {
                "status": selected["status"],
                "failurePhase": selected.get("failurePhase"),
                "artifact": _artifact_result_payload(selected.get("artifact")),
                "diagnostics": [
                    dict(diagnostic)
                    for diagnostic in selected.get("diagnostics", [])
                    if isinstance(diagnostic, Mapping)
                ],
            }
        )
        return case_payload

    artifact = selected["artifact"]
    artifact_path = _runtime_artifact_path(artifact, root_path=root_path)
    adapter_contract, contract_diagnostics = _runtime_adapter_contract_with_diagnostics(
        test_case.fixture, artifact
    )
    request = RuntimeExecutionRequest(
        fixture=test_case.fixture,
        artifact=artifact,
        artifact_path=artifact_path,
        project_root=root_path,
        adapter_contract=adapter_contract,
        diagnostics=contract_diagnostics,
    )
    execution_plan = prepare_runtime_execution(request)
    diagnostics = list(execution_plan.diagnostics)
    missing = _missing_platform_requirements(test_case.platform_requirements)
    if _runtime_diagnostics_have_errors(diagnostics):
        status = RUNTIME_FAILED
        failure_phase = "runtime-setup"
    elif missing["tools"] or missing["environment"]:
        diagnostics.append(
            _runtime_test_platform_skip_diagnostic(
                test_case,
                artifact,
                missing=missing,
            )
        )
        status = SKIPPED
        failure_phase = "platform-requirements"
    else:
        status = "planned"
        failure_phase = None
    case_payload.update(
        {
            "status": status,
            "artifact": _artifact_result_payload(artifact),
            "runtimeAdapter": adapter_contract.to_json(),
            "runtimeExecution": execution_plan.to_json(),
            "diagnostics": diagnostics,
        }
    )
    if failure_phase is not None:
        case_payload["failurePhase"] = failure_phase
    return case_payload


def _runtime_test_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    statuses = Counter(case.get("status") for case in cases)
    failed_count = statuses[TRANSLATION_FAILED] + statuses[RUNTIME_FAILED]
    failed_count += statuses[COMPARISON_FAILED]
    return {
        "testCount": len(cases),
        "plannedCount": statuses["planned"],
        "skippedCount": statuses[SKIPPED],
        "unavailableCount": statuses[UNAVAILABLE],
        "translationFailedCount": statuses[TRANSLATION_FAILED],
        "runtimeFailedCount": statuses[RUNTIME_FAILED],
        "comparisonFailedCount": statuses[COMPARISON_FAILED],
        "failedCount": failed_count,
    }


def _runtime_test_planned_result(
    test_case: RuntimeTestCase, plan_case: Mapping[str, Any]
) -> dict[str, Any]:
    executor_key = test_case.fixture.executor
    status = str(plan_case.get("status"))
    executor_payload = None
    if status == SKIPPED:
        diagnostics = [
            diagnostic
            for diagnostic in _runtime_record_sequence(plan_case.get("diagnostics"))
            if isinstance(diagnostic, Mapping)
        ]
        skip_diagnostic = diagnostics[-1] if diagnostics else {}
        executor_payload = {
            "key": executor_key,
            "status": SKIPPED,
            "message": skip_diagnostic.get("message"),
            "details": {
                "platformRequirements": plan_case.get("platformRequirements", {}),
                "missingTools": skip_diagnostic.get("missingTools", []),
                "missingEnvironment": skip_diagnostic.get("missingEnvironment", []),
            },
        }
    result = {
        "fixture": test_case.fixture.id,
        "selector": test_case.fixture.selector.to_json(),
        "status": status,
        "artifact": plan_case.get("artifact"),
        "executor": executor_payload,
        "comparisons": [],
        "diagnostics": [
            dict(diagnostic)
            for diagnostic in _runtime_record_sequence(plan_case.get("diagnostics"))
            if isinstance(diagnostic, Mapping)
        ],
    }
    if test_case.fixture.entry_point is not None:
        result["entryPoint"] = test_case.fixture.entry_point
    for key in ("runtimeAdapter", "runtimeExecution", "failurePhase"):
        if key in plan_case:
            result[key] = plan_case[key]
    return result


def _runtime_test_missing_result(test_case: RuntimeTestCase) -> dict[str, Any]:
    return _fixture_result(
        test_case.fixture,
        status=RUNTIME_FAILED,
        failure_phase="runtime",
        diagnostics=[
            _diagnostic(
                "error",
                "project.runtime-test.result-missing",
                "Runtime test did not produce a result.",
            )
        ],
    )


def _runtime_test_executor_registry(
    adapters: Sequence[RuntimeTestAdapterSpec],
    executors: Mapping[str, Any] | Sequence[Any] | None,
) -> dict[str, Any]:
    registry = _executor_registry(executors)
    for adapter in adapters:
        executor_key = _normalize_target(adapter.executor or adapter.adapter_id)
        executor = registry.get(executor_key)
        if executor is None:
            registry[executor_key] = RuntimeParityExecutor(adapter)
        elif _is_runtime_parity_adapter(executor):
            registry[executor_key] = RuntimeParityExecutor(adapter, executor)
    return registry


def _is_runtime_parity_adapter(value: Any) -> bool:
    if isinstance(value, RuntimeParityExecutor):
        return False
    required_methods = ("prepare_buffers", "dispatch", "collect_outputs")
    return all(callable(getattr(value, method, None)) for method in required_methods)


def _run_native_runtime_command(
    command: Sequence[str], *, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )


def _native_runtime_artifact_snapshot(
    artifact: Mapping[str, Any],
    artifact_path: Path,
    *,
    temp_dir: Path,
    target: str | None,
    pinned_identity: RuntimeArtifactIdentity | None = None,
) -> _NativeRuntimeArtifactSnapshot:
    identity_source: Mapping[str, Any] = (
        pinned_identity.to_json() if pinned_identity is not None else artifact
    )
    expected_identity, identity_errors = _native_runtime_expected_artifact_identity(
        identity_source
    )
    context = _native_runtime_artifact_identity_context(
        identity_source,
        artifact_path,
        target=target,
        expected_identity=expected_identity,
    )
    try:
        content = artifact_path.read_bytes()
    except OSError as exc:
        details = {
            **context,
            "verificationStatus": "failed",
            "observedIdentity": None,
            "reasonKind": "artifact-snapshot-read-failed",
            "error": str(exc),
        }
        raise RuntimeAdapterSetupError(
            "Native runtime artifact could not be captured for execution.",
            diagnostic_code="project.runtime-verification.artifact-snapshot-failed",
            details=details,
        ) from exc

    observed_identity = {
        "sizeBytes": len(content),
        "hash": {
            "algorithm": "sha256",
            "value": hashlib.sha256(content).hexdigest(),
        },
    }
    if identity_errors:
        details = {
            **context,
            "verificationStatus": "failed",
            "observedIdentity": observed_identity,
            "reasonKind": "artifact-identity-invalid",
            "identityErrors": identity_errors,
        }
        raise RuntimeAdapterSetupError(
            "Native runtime artifact identity metadata is invalid.",
            diagnostic_code="project.runtime-verification.artifact-identity-invalid",
            details=details,
        )

    mismatched_fields = []
    expected_size = expected_identity.get("sizeBytes")
    if expected_size is not None and expected_size != observed_identity["sizeBytes"]:
        mismatched_fields.append("sizeBytes")
    expected_hash = expected_identity.get("hash")
    if (
        isinstance(expected_hash, Mapping)
        and expected_hash["value"] != observed_identity["hash"]["value"]
    ):
        mismatched_fields.append("hash")
    if mismatched_fields:
        details = {
            **context,
            "verificationStatus": "failed",
            "observedIdentity": observed_identity,
            "reasonKind": "artifact-identity-mismatch",
            "mismatchedFields": mismatched_fields,
        }
        raise RuntimeAdapterSetupError(
            "Native runtime artifact identity changed before execution.",
            diagnostic_code="project.runtime-verification.artifact-identity-mismatch",
            details=details,
        )

    snapshot_dir = temp_dir / "artifact-snapshot"
    snapshot_path = snapshot_dir / artifact_path.name
    try:
        snapshot_dir.mkdir()
        with snapshot_path.open("xb") as snapshot_file:
            snapshot_file.write(content)
    except OSError as exc:
        details = {
            **context,
            "verificationStatus": "failed",
            "observedIdentity": observed_identity,
            "reasonKind": "artifact-snapshot-write-failed",
            "error": str(exc),
        }
        raise RuntimeAdapterSetupError(
            "Native runtime artifact snapshot could not be materialized.",
            diagnostic_code="project.runtime-verification.artifact-snapshot-failed",
            details=details,
        ) from exc

    verification_status = "verified" if expected_identity else "not-recorded"
    verification = {
        **context,
        "verificationStatus": verification_status,
        "observedIdentity": observed_identity,
        "snapshotPath": str(snapshot_path),
    }
    return _NativeRuntimeArtifactSnapshot(
        path=snapshot_path,
        verification=verification,
    )


def _native_runtime_expected_artifact_identity(
    artifact: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    identity: dict[str, Any] = {}
    errors = []

    size_bytes = artifact.get("sizeBytes")
    if size_bytes is not None:
        identity["sizeBytes"] = size_bytes
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
            or size_bytes > ((1 << 64) - 1)
        ):
            errors.append("sizeBytes must be an unsigned 64-bit integer")

    artifact_hash = artifact.get("hash")
    if artifact_hash is not None:
        identity["hash"] = (
            dict(artifact_hash) if isinstance(artifact_hash, Mapping) else artifact_hash
        )
        digest = (
            artifact_hash.get("value") if isinstance(artifact_hash, Mapping) else None
        )
        hash_fields = (
            frozenset(artifact_hash)
            if isinstance(artifact_hash, Mapping)
            else frozenset()
        )
        if (
            not isinstance(artifact_hash, Mapping)
            or hash_fields != frozenset(("algorithm", "value"))
            or artifact_hash.get("algorithm") != "sha256"
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            errors.append(
                "hash must contain exactly algorithm and a lowercase SHA-256 value"
            )

    if (size_bytes is None) != (artifact_hash is None):
        errors.append("sizeBytes and hash must be recorded together")

    return identity, errors


def _native_runtime_artifact_identity_context(
    artifact: Mapping[str, Any],
    artifact_path: Path,
    *,
    target: str | None,
    expected_identity: Mapping[str, Any],
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "target": target,
        "artifactPath": str(artifact_path),
        "expectedIdentity": dict(expected_identity) or None,
    }
    for field_name, detail_name in (
        ("id", "artifactId"),
        ("variant", "variant"),
        ("variantKey", "variantKey"),
    ):
        value = artifact.get(field_name)
        if value is not None:
            context[detail_name] = value
    return context


def _native_runtime_command_result(
    command: Sequence[str], result: Any
) -> dict[str, Any]:
    if isinstance(result, Mapping):
        returncode = result.get("returncode")
        if returncode is None:
            status = result.get("status", 0)
            if isinstance(status, str):
                returncode = 0 if status.strip().lower() in EXECUTOR_OK_STATUSES else 1
            else:
                returncode = status
        return {
            "command": list(command),
            "returncode": int(returncode),
            "stdout": str(result.get("stdout", "")),
            "stderr": str(result.get("stderr", "")),
        }
    returncode = getattr(result, "returncode", 0)
    stdout = getattr(result, "stdout", "")
    stderr = getattr(result, "stderr", "")
    return {
        "command": list(command),
        "returncode": int(returncode),
        "stdout": "" if stdout is None else str(stdout),
        "stderr": "" if stderr is None else str(stderr),
    }


def _native_resource_key(binding: RuntimeResourceBinding) -> str:
    if binding.name is not None:
        return binding.name
    if binding.binding_id is not None:
        return binding.binding_id
    if binding.binding is not None:
        if binding.set is not None:
            return f"{binding.set}:{binding.binding}"
        return str(binding.binding)
    if binding.index is not None:
        return str(binding.index)
    return "resource"


def _native_constant_key(constant: RuntimeSpecializationConstant) -> str | None:
    if constant.name is not None:
        return constant.name
    if constant.constant_id is not None:
        return str(constant.constant_id)
    return None


def _native_entry_point_name(state: RuntimeExecutionState) -> str | None:
    dispatch = state.plan.dispatch
    if dispatch is not None and dispatch.entry_point is not None:
        return dispatch.entry_point
    contract = state.request.adapter_contract
    if contract.entry_points:
        return contract.entry_points[0].name
    entry_point = state.request.artifact.get("entryPoint")
    return entry_point if isinstance(entry_point, str) and entry_point.strip() else None


def _native_runtime_artifact_format(
    request: RuntimeExecutionRequest,
) -> str | None:
    for field in ("artifactFormat", "format"):
        artifact_format = request.artifact.get(field)
        if isinstance(artifact_format, str) and artifact_format.strip():
            return artifact_format.strip()
    return None


def _opengl_runtime_constant_is_specialization(
    constant: RuntimeSpecializationConstant,
) -> bool:
    kind = str(constant.kind or "").strip().lower().replace("_", "-")
    return kind in {"specialization-constant", "function-constant"}


def _opengl_runtime_specialization_bindings(
    state: RuntimeExecutionState,
) -> tuple[RuntimeBoundConstant, ...]:
    return tuple(
        binding
        for binding in state.plan.constant_bindings
        if _opengl_runtime_constant_is_specialization(binding.constant)
    )


def _native_hlsl_profile(state: RuntimeExecutionState) -> str:
    artifact = state.request.artifact
    metadata = state.request.adapter_contract.metadata
    for source in (artifact, metadata):
        for key in ("profile", "targetProfile", "shaderModel"):
            value = source.get(key) if isinstance(source, Mapping) else None
            if isinstance(value, str) and value.strip():
                return value
    entry_point = None
    contract = state.request.adapter_contract
    if contract.entry_points:
        entry_point = contract.entry_points[0]
    if entry_point is not None:
        for key in ("profile", "targetProfile", "shaderModel"):
            value = entry_point.metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value
        if entry_point.stage == "fragment":
            return "ps_6_0"
        if entry_point.stage == "vertex":
            return "vs_6_0"
    return "cs_6_0"


def _native_glsl_stage(state: RuntimeExecutionState, artifact_path: Path) -> str:
    artifact = state.request.artifact
    stage = artifact.get("stage")
    if isinstance(stage, str):
        normalized = stage.strip().lower()
        if normalized in {"compute", "comp"}:
            return "comp"
        if normalized in {"fragment", "frag", "pixel"}:
            return "frag"
        if normalized in {"vertex", "vert"}:
            return "vert"
    suffix = artifact_path.suffix.lower()
    if suffix in {".comp", ".compute"}:
        return "comp"
    if suffix in {".frag", ".fs", ".ps"}:
        return "frag"
    if suffix in {".vert", ".vs"}:
        return "vert"
    return "comp"


def _runtime_test_platform_skip_diagnostic(
    test_case: RuntimeTestCase,
    artifact: Mapping[str, Any],
    *,
    missing: Mapping[str, list[str]],
) -> dict[str, Any]:
    missing_labels = list(missing.get("tools", [])) + list(
        missing.get("environment", [])
    )
    message = (
        "Runtime test skipped because platform requirements are unavailable: "
        + ", ".join(missing_labels)
    )
    return _runtime_execution_diagnostic(
        "note",
        "project.runtime-test.platform-requirements-unavailable",
        message,
        artifact,
        fixture=test_case.fixture.id,
        adapter=test_case.adapter,
        platformRequirements=test_case.platform_requirements.to_json(),
        missingTools=list(missing.get("tools", [])),
        missingEnvironment=list(missing.get("environment", [])),
    )


def _missing_platform_requirements(
    requirements: RuntimePlatformRequirements,
) -> dict[str, list[str]]:
    return {
        "tools": [
            tool for tool in requirements.required_tools if shutil.which(tool) is None
        ],
        "environment": [
            name
            for name in requirements.required_environment
            if not os.environ.get(name)
        ],
    }


def _load_toml(path: Path) -> dict[str, Any]:
    import tomllib

    with path.open("rb") as handle:
        return tomllib.load(handle)


def _filesystem_path_arg(value: Any, *, field_name: str) -> Path:
    try:
        path_value = os.fspath(value)
    except TypeError as exc:
        raise RuntimeVerificationError(
            f"{field_name} must be a string or path-like object returning str."
        ) from exc
    if not isinstance(path_value, str):
        raise RuntimeVerificationError(
            f"{field_name} must be a string or path-like object returning str."
        )
    if not path_value.strip():
        raise RuntimeVerificationError(f"{field_name} must be non-empty.")
    return Path(path_value)


def _parse_runtime_fixture(value: Any, *, index: int) -> RuntimeFixture:
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"fixtures[{index}] must be an object.")
    fixture_id = _required_string(value.get("id"), field_name=f"fixtures[{index}].id")
    selector = _parse_artifact_selector(value, field_name=f"fixtures[{index}]")
    default_tolerance = _parse_tolerance(
        value.get("defaultTolerance", value.get("tolerance")),
        field_name=f"fixtures[{index}].defaultTolerance",
    )
    inputs = _parse_runtime_value_list(
        value.get("inputs", []), field_name=f"fixtures[{index}].inputs"
    )
    outputs_payload = value.get("expectedOutputs", value.get("outputs", []))
    expected_outputs = tuple(
        _parse_runtime_value(
            output,
            field_name=f"fixtures[{index}].expectedOutputs[{output_index}]",
            default_tolerance=default_tolerance,
        )
        for output_index, output in enumerate(
            _required_sequence(
                outputs_payload, field_name=f"fixtures[{index}].expectedOutputs"
            )
        )
    )
    adapter_contract = _parse_runtime_adapter_contract(
        value.get("runtimeAdapter", value.get("adapterContract")),
        field_name=f"fixtures[{index}].runtimeAdapter",
    )
    executor = _optional_string(
        value.get("executor"), field_name=f"fixtures[{index}].executor"
    )
    metadata = value.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RuntimeVerificationError(f"fixtures[{index}].metadata must be an object.")
    return RuntimeFixture(
        id=fixture_id,
        selector=selector,
        entry_point=_optional_string(
            value.get("entryPoint", value.get("entry_point")),
            field_name=f"fixtures[{index}].entryPoint",
        ),
        inputs=inputs,
        expected_outputs=expected_outputs,
        default_tolerance=default_tolerance,
        adapter_contract=adapter_contract,
        executor=executor,
        metadata=dict(metadata),
    )


def _parse_artifact_selector(value: Mapping[str, Any], *, field_name: str):
    selector_payload = (
        value.get("artifactSelector")
        if "artifactSelector" in value
        else value.get("selector", value.get("artifact", None))
    )
    if selector_payload is None:
        selector_payload = {
            key: value[key]
            for key in ("source", "target", "variant", "stage", "path", "artifactId")
            if key in value
        }
    if not isinstance(selector_payload, Mapping):
        raise RuntimeVerificationError(f"{field_name}.selector must be an object.")
    artifact_id = selector_payload.get("id", selector_payload.get("artifactId"))
    target = _optional_string(
        selector_payload.get("target"), field_name=f"{field_name}.selector.target"
    )
    selector = RuntimeArtifactSelector(
        source=_optional_string(
            selector_payload.get("source"), field_name=f"{field_name}.selector.source"
        ),
        target=_normalize_target(target) if target is not None else None,
        variant=_optional_string(
            selector_payload.get("variant"), field_name=f"{field_name}.selector.variant"
        ),
        stage=_optional_string(
            selector_payload.get("stage"), field_name=f"{field_name}.selector.stage"
        ),
        path=_optional_string(
            selector_payload.get("path"), field_name=f"{field_name}.selector.path"
        ),
        artifact_id=_optional_string(
            artifact_id, field_name=f"{field_name}.selector.id"
        ),
    )
    if not selector.to_json():
        raise RuntimeVerificationError(
            f"{field_name}.selector must identify an artifact."
        )
    return selector


def _parse_runtime_adapter_contract(
    value: Any, *, field_name: str
) -> RuntimeAdapterContract | None:
    if value is None:
        return None
    if isinstance(value, RuntimeAdapterContract):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    metadata = _parse_runtime_metadata(
        value.get("metadata", {}), field_name=f"{field_name}.metadata"
    )
    dispatch = (
        _parse_runtime_dispatch_geometry(
            value.get("dispatch", value.get("dispatchGeometry")),
            field_name=f"{field_name}.dispatch",
        )
        if "dispatch" in value or "dispatchGeometry" in value
        else None
    )
    return RuntimeAdapterContract(
        contract_id=_optional_string(value.get("id"), field_name=f"{field_name}.id"),
        entry_points=tuple(
            _parse_runtime_entry_point(
                entry_point, field_name=f"{field_name}.entryPoints[{index}]"
            )
            for index, entry_point in enumerate(
                _required_sequence(
                    value.get("entryPoints", []),
                    field_name=f"{field_name}.entryPoints",
                )
            )
        ),
        resource_bindings=tuple(
            _parse_runtime_resource_binding(
                binding, field_name=f"{field_name}.resourceBindings[{index}]"
            )
            for index, binding in enumerate(
                _required_sequence(
                    value.get("resourceBindings", value.get("resources", [])),
                    field_name=f"{field_name}.resourceBindings",
                )
            )
        ),
        specialization_constants=_parse_runtime_specialization_constants(
            value, field_name=field_name
        ),
        dispatch=dispatch,
        validation_hooks=tuple(
            _parse_runtime_validation_hook(
                hook, field_name=f"{field_name}.validationHooks[{index}]"
            )
            for index, hook in enumerate(
                _required_sequence(
                    value.get("validationHooks", []),
                    field_name=f"{field_name}.validationHooks",
                )
            )
        ),
        metadata=metadata,
    )


def _parse_runtime_entry_point(value: Any, *, field_name: str) -> RuntimeEntryPoint:
    if isinstance(value, RuntimeEntryPoint):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    execution_config = value.get("executionConfig", {})
    if execution_config is None:
        execution_config = {}
    if not isinstance(execution_config, Mapping):
        raise RuntimeVerificationError(
            f"{field_name}.executionConfig must be an object."
        )
    return RuntimeEntryPoint(
        name=_required_string(value.get("name"), field_name=f"{field_name}.name"),
        stage=_optional_string(value.get("stage"), field_name=f"{field_name}.stage"),
        execution_config=dict(execution_config),
        workgroup_size=_parse_runtime_vector(
            value.get("workgroupSize"),
            field_name=f"{field_name}.workgroupSize",
            integer_only=False,
        ),
        parameters=tuple(
            _parse_runtime_metadata(
                parameter, field_name=f"{field_name}.parameters[{index}]"
            )
            for index, parameter in enumerate(
                _required_sequence(
                    value.get("parameters", []), field_name=f"{field_name}.parameters"
                )
            )
        ),
        metadata=_parse_runtime_metadata(
            value.get("metadata", {}), field_name=f"{field_name}.metadata"
        ),
    )


def _parse_runtime_resource_binding(
    value: Any, *, field_name: str
) -> RuntimeResourceBinding:
    if isinstance(value, RuntimeResourceBinding):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    binding_id = _optional_string(value.get("id"), field_name=f"{field_name}.id")
    name = _optional_string(value.get("name"), field_name=f"{field_name}.name")
    kind = _optional_string(value.get("kind"), field_name=f"{field_name}.kind")
    index = value.get("index")
    if index is not None and (
        not isinstance(index, int) or isinstance(index, bool) or index < 0
    ):
        raise RuntimeVerificationError(
            f"{field_name}.index must be a non-negative integer."
        )
    if binding_id is None and name is None and value.get("binding") is None:
        raise RuntimeVerificationError(
            f"{field_name} must identify a resource by id, name, or binding."
        )
    metadata = _parse_runtime_contract_item_metadata(value, field_name=field_name)
    if "scalarLayout" in metadata:
        metadata["scalarLayout"] = _parse_runtime_scalar_layout(
            metadata["scalarLayout"],
            field_name=f"{field_name}.metadata.scalarLayout",
        )
    if "scalarLayout" in value:
        metadata["scalarLayout"] = _parse_runtime_scalar_layout(
            value.get("scalarLayout"),
            field_name=f"{field_name}.scalarLayout",
        )
    if "required" in value:
        metadata["required"] = _optional_bool(
            value.get("required"), field_name=f"{field_name}.required"
        )
    status = _optional_string(value.get("status"), field_name=f"{field_name}.status")
    if status is not None:
        metadata["status"] = status
    return RuntimeResourceBinding(
        binding_id=binding_id,
        name=name,
        kind=kind,
        type_name=_optional_string(value.get("type"), field_name=f"{field_name}.type"),
        set=value.get("set"),
        binding=value.get("binding"),
        index=index,
        access=_optional_string(value.get("access"), field_name=f"{field_name}.access"),
        value=_optional_string(value.get("value"), field_name=f"{field_name}.value"),
        metadata=metadata,
    )


def _parse_runtime_scalar_layout(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    return dict(value)


def _parse_runtime_specialization_constants(
    value: Mapping[str, Any], *, field_name: str
) -> tuple[RuntimeSpecializationConstant, ...]:
    constants: list[RuntimeSpecializationConstant] = []
    for key, default_kind in (
        ("specializationConstants", "specialization-constant"),
        ("functionConstants", "function-constant"),
    ):
        for index, constant in enumerate(
            _required_sequence(value.get(key, []), field_name=f"{field_name}.{key}")
        ):
            constants.append(
                _parse_runtime_specialization_constant(
                    constant,
                    field_name=f"{field_name}.{key}[{index}]",
                    default_kind=default_kind,
                )
            )
    return tuple(constants)


def _parse_runtime_specialization_constant(
    value: Any, *, field_name: str, default_kind: str
) -> RuntimeSpecializationConstant:
    if isinstance(value, RuntimeSpecializationConstant):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    name = _optional_string(value.get("name"), field_name=f"{field_name}.name")
    constant_id = value.get("id", value.get("constantId"))
    if name is None and constant_id is None:
        raise RuntimeVerificationError(
            f"{field_name} must identify a constant by name or id."
        )
    value_provenance = value.get("valueProvenance", {})
    if not isinstance(value_provenance, Mapping):
        raise RuntimeVerificationError(
            f"{field_name}.valueProvenance must be an object."
        )
    return RuntimeSpecializationConstant(
        name=name,
        constant_id=constant_id,
        kind=(
            _optional_string(value.get("kind"), field_name=f"{field_name}.kind")
            or default_kind
        ),
        dtype=_optional_string(
            value.get("dtype", value.get("sourceType")),
            field_name=f"{field_name}.dtype",
        ),
        source_type=_optional_string(
            value.get("sourceType"), field_name=f"{field_name}.sourceType"
        ),
        value=value.get("concreteValue", value.get("value")),
        default=value.get("defaultValue", value.get("default")),
        required=_optional_bool(
            value.get("required", False), field_name=f"{field_name}.required"
        ),
        overridden=(
            _optional_bool(
                value.get("overridden"), field_name=f"{field_name}.overridden"
            )
            if "overridden" in value
            else None
        ),
        override_status=_optional_string(
            value.get("overrideStatus"),
            field_name=f"{field_name}.overrideStatus",
        ),
        status=_optional_string(value.get("status"), field_name=f"{field_name}.status"),
        value_provenance=dict(value_provenance),
        metadata=_parse_runtime_contract_item_metadata(value, field_name=field_name),
    )


def _parse_runtime_dispatch_geometry(
    value: Any, *, field_name: str
) -> RuntimeDispatchGeometry:
    if isinstance(value, RuntimeDispatchGeometry):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    thread_grid_size = ()
    if "threadGridSize" in value:
        thread_grid_size = _parse_runtime_vector(
            value["threadGridSize"],
            field_name=f"{field_name}.threadGridSize",
            integer_only=True,
        )
        if not 1 <= len(thread_grid_size) <= 3 or any(
            extent == 0 for extent in thread_grid_size
        ):
            raise RuntimeVerificationError(
                f"{field_name}.threadGridSize must contain one to three positive integers."
            )
    return RuntimeDispatchGeometry(
        entry_point=_optional_string(
            value.get("entryPoint", value.get("entry_point")),
            field_name=f"{field_name}.entryPoint",
        ),
        workgroup_size=_parse_runtime_vector(
            value.get("workgroupSize"),
            field_name=f"{field_name}.workgroupSize",
            integer_only=False,
        ),
        workgroup_count=_parse_runtime_vector(
            value.get("workgroupCount"),
            field_name=f"{field_name}.workgroupCount",
            integer_only=True,
        ),
        global_size=_parse_runtime_vector(
            value.get("globalSize"),
            field_name=f"{field_name}.globalSize",
            integer_only=True,
        ),
        grid_size=_parse_runtime_vector(
            value.get("gridSize"),
            field_name=f"{field_name}.gridSize",
            integer_only=True,
        ),
        thread_grid_size=thread_grid_size,
        metadata=_parse_runtime_metadata(
            value.get("metadata", {}), field_name=f"{field_name}.metadata"
        ),
    )


def _parse_runtime_validation_hook(
    value: Any, *, field_name: str
) -> RuntimeValidationHook:
    if isinstance(value, RuntimeValidationHook):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    return RuntimeValidationHook(
        name=_required_string(value.get("name"), field_name=f"{field_name}.name"),
        phase=(
            _optional_string(value.get("phase"), field_name=f"{field_name}.phase")
            or "pre-run"
        ),
        required=_optional_bool(
            value.get("required", True), field_name=f"{field_name}.required"
        ),
        metadata=_parse_runtime_contract_item_metadata(value, field_name=field_name),
    )


def _parse_runtime_contract_item_metadata(
    value: Mapping[str, Any], *, field_name: str
) -> dict[str, Any]:
    metadata = _parse_runtime_metadata(
        value.get("metadata", {}), field_name=f"{field_name}.metadata"
    )
    entry_points = list(_runtime_metadata_entry_points(metadata))
    for key in ("entryPoint", "entry_point"):
        if key not in value:
            continue
        entry_point = _optional_string(value.get(key), field_name=f"{field_name}.{key}")
        if entry_point is not None:
            entry_points.append(entry_point)
    for key in ("entryPoints", "entry_points"):
        if key not in value:
            continue
        entry_points.extend(
            _string_tuple(value.get(key), field_name=f"{field_name}.{key}")
        )
    if entry_points:
        metadata["entryPoints"] = _dedupe_strings(entry_points)
    return metadata


def _parse_runtime_value_list(value: Any, *, field_name: str):
    return tuple(
        _parse_runtime_value(item, field_name=f"{field_name}[{index}]")
        for index, item in enumerate(_required_sequence(value, field_name=field_name))
    )


def _parse_runtime_value(
    value: Any,
    *,
    field_name: str,
    default_tolerance: RuntimeTolerance | None = None,
) -> RuntimeValue:
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    name = _required_string(value.get("name"), field_name=f"{field_name}.name")
    kind = (
        _optional_string(value.get("kind"), field_name=f"{field_name}.kind") or "buffer"
    )
    dtype = _optional_string(value.get("dtype"), field_name=f"{field_name}.dtype")
    shape = _parse_shape(value.get("shape"), field_name=f"{field_name}.shape")
    tolerance = (
        _parse_tolerance(value["tolerance"], field_name=f"{field_name}.tolerance")
        if "tolerance" in value
        else default_tolerance
    )
    metadata = value.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RuntimeVerificationError(f"{field_name}.metadata must be an object.")
    metadata = dict(metadata)
    aliases = []
    for alias_key in _RUNTIME_RESOURCE_ALIAS_KEYS:
        if alias_key not in value:
            continue
        aliases.extend(
            _parse_runtime_aliases(
                value.get(alias_key), field_name=f"{field_name}.{alias_key}"
            )
        )
    if aliases:
        existing_aliases = _runtime_metadata_aliases(metadata)
        metadata["aliases"] = _dedupe_strings((*existing_aliases, *aliases))
    values = value.get("values")
    if "values" not in value and "value" in value:
        values = value.get("value")
    encoding = value.get("encoding")
    try:
        validate_value_encoding(encoding, dtype, values)
    except ValueError as exc:
        raise RuntimeVerificationError(f"{field_name}.encoding: {exc}") from exc
    allocation = _parse_runtime_allocation_view(
        value.get("allocation"),
        field_name=f"{field_name}.allocation",
    )
    return RuntimeValue(
        name=name,
        kind=kind,
        dtype=dtype,
        shape=shape,
        values=values,
        tolerance=tolerance,
        metadata=metadata,
        allocation=allocation,
        encoding=encoding,
    )


_RUNTIME_RESOURCE_ALIAS_KEYS = ("aliases", "resourceAliases", "bindingAliases")
_RUNTIME_RESOURCE_LOGICAL_SUFFIXES = (
    "_Buffer",
    "Buffer",
    "_Uniform",
    "Uniform",
    "_Args",
    "Args",
)


def _parse_runtime_allocation_view(
    value: Any, *, field_name: str
) -> RuntimeAllocationView | None:
    if value is None:
        return None
    if isinstance(value, RuntimeAllocationView):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    allocation_id = _required_string(value.get("id"), field_name=f"{field_name}.id")

    def byte_field(name: str, *, default: int | None = None) -> int | None:
        raw = value.get(name, default)
        if raw is None:
            return None
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise RuntimeVerificationError(
                f"{field_name}.{name} must be a non-negative integer."
            )
        return raw

    byte_offset = byte_field("byteOffset", default=0)
    byte_length = byte_field("byteLength")
    allocation_byte_length = byte_field("allocationByteLength")
    if byte_length == 0:
        raise RuntimeVerificationError(f"{field_name}.byteLength must be positive.")
    if allocation_byte_length == 0:
        raise RuntimeVerificationError(
            f"{field_name}.allocationByteLength must be positive."
        )
    return RuntimeAllocationView(
        allocation_id=allocation_id,
        byte_offset=byte_offset or 0,
        byte_length=byte_length,
        allocation_byte_length=allocation_byte_length,
    )


def _parse_runtime_aliases(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        alias = value.strip()
        return (alias,) if alias else ()
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise RuntimeVerificationError(f"{field_name} must be a string or list.")
    aliases: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise RuntimeVerificationError(f"{field_name}[{index}] must be a string.")
        alias = item.strip()
        if alias:
            aliases.append(alias)
    return tuple(aliases)


def _dedupe_strings(values: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def _parse_shape(value: Any, *, field_name: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise RuntimeVerificationError(f"{field_name} must be a list of integers.")
    shape: list[int] = []
    for index, item in enumerate(value):
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise RuntimeVerificationError(
                f"{field_name}[{index}] must be a non-negative integer."
            )
        shape.append(item)
    return tuple(shape)


def _parse_runtime_vector(
    value: Any, *, field_name: str, integer_only: bool
) -> tuple[Any, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        expected = "integers" if integer_only else "scalars"
        raise RuntimeVerificationError(f"{field_name} must be a list of {expected}.")
    vector: list[Any] = []
    for index, item in enumerate(value):
        if integer_only:
            if not isinstance(item, int) or isinstance(item, bool) or item < 0:
                raise RuntimeVerificationError(
                    f"{field_name}[{index}] must be a non-negative integer."
                )
            vector.append(item)
            continue
        if isinstance(item, (str, int, float)) and not isinstance(item, bool):
            vector.append(item)
            continue
        raise RuntimeVerificationError(f"{field_name}[{index}] must be a scalar.")
    return tuple(vector)


def _parse_runtime_metadata(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    return dict(value)


def _parse_tolerance(
    value: RuntimeTolerance | Mapping[str, Any] | None, *, field_name: str
) -> RuntimeTolerance:
    if value is None:
        return RuntimeTolerance()
    if isinstance(value, RuntimeTolerance):
        return value
    if not isinstance(value, Mapping):
        raise RuntimeVerificationError(f"{field_name} must be an object.")
    absolute = value.get("absolute", value.get("atol", 0.0))
    relative = value.get("relative", value.get("rtol", 0.0))
    return RuntimeTolerance(
        absolute=_non_negative_float(absolute, field_name=f"{field_name}.absolute"),
        relative=_non_negative_float(relative, field_name=f"{field_name}.relative"),
    )


def _non_negative_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise RuntimeVerificationError(f"{field_name} must be a non-negative number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeVerificationError(
            f"{field_name} must be a non-negative number."
        ) from exc
    if math.isnan(parsed) or parsed < 0:
        raise RuntimeVerificationError(f"{field_name} must be a non-negative number.")
    return parsed


def _required_sequence(value: Any, *, field_name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise RuntimeVerificationError(f"{field_name} must be a list.")
    return value


def _required_string(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeVerificationError(f"{field_name} must be a non-empty string.")
    return value


def _optional_string(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeVerificationError(f"{field_name} must be a non-empty string.")
    return value


def _optional_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise RuntimeVerificationError(f"{field_name} must be a boolean.")
    return value


def _normalize_target(target: str) -> str:
    return normalize_backend_name(target) or target.strip().lower()


def _load_artifact_payload(
    artifact_report: str | os.PathLike[str] | Mapping[str, Any],
) -> tuple[Mapping[str, Any], Path | None]:
    if isinstance(artifact_report, Mapping):
        return artifact_report, None
    path = _filesystem_path_arg(artifact_report, field_name="Artifact report path")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeVerificationError(
            f"Artifact report could not be read: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeVerificationError(
            f"Artifact report is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise RuntimeVerificationError("Artifact report must be a JSON object.")
    return payload, path


def _load_fixture_argument(
    fixtures: (
        str
        | os.PathLike[str]
        | Mapping[str, Any]
        | Sequence[RuntimeFixture | Mapping[str, Any]]
    ),
) -> tuple[list[RuntimeFixture], Path | None]:
    if isinstance(fixtures, (str, os.PathLike)):
        path = _filesystem_path_arg(fixtures, field_name="Runtime fixture path")
        return load_runtime_verification_fixtures(path), path
    if isinstance(fixtures, Mapping):
        return parse_runtime_verification_fixtures(fixtures), None
    if not isinstance(fixtures, Sequence):
        raise RuntimeVerificationError(
            "Runtime fixtures must be a fixture path or list."
        )
    parsed = [
        (
            fixture
            if isinstance(fixture, RuntimeFixture)
            else _parse_runtime_fixture(fixture, index=index)
        )
        for index, fixture in enumerate(fixtures)
    ]
    return parsed, None


def _runtime_project_root(
    payload: Mapping[str, Any],
    *,
    artifact_source: Path | None,
    override: str | os.PathLike[str] | None,
) -> Path | None:
    if override is not None:
        return _filesystem_path_arg(override, field_name="Project root").resolve()
    package_root = payload.get("packageRoot")
    if isinstance(package_root, str) and package_root.strip():
        return Path(package_root).resolve()
    project = payload.get("project")
    if isinstance(project, Mapping):
        root = project.get("root")
        if isinstance(root, str) and root.strip():
            return Path(root).resolve()
    if artifact_source is not None:
        return artifact_source.parent.resolve()
    return None


def _executor_registry(executors: Mapping[str, Any] | Sequence[Any] | None):
    registry: dict[str, Any] = {}
    if executors is None:
        return registry
    if isinstance(executors, Mapping):
        for key, executor in executors.items():
            if not isinstance(key, str) or not key.strip():
                raise RuntimeVerificationError(
                    "Executor registry keys must be strings."
                )
            registry[_normalize_target(key)] = executor
        return registry
    if not isinstance(executors, Sequence) or isinstance(
        executors, (str, bytes, bytearray)
    ):
        raise RuntimeVerificationError("Executors must be a mapping or list.")
    for executor in executors:
        targets = getattr(executor, "targets", None)
        if isinstance(targets, str):
            targets = [targets]
        if not targets:
            target = getattr(executor, "target", None)
            targets = [target] if isinstance(target, str) else []
        if not targets:
            raise RuntimeVerificationError(
                "Executor list entries must expose target or targets."
            )
        for target in targets:
            registry[_normalize_target(target)] = executor
    return registry


def _verify_runtime_fixture(
    fixture: RuntimeFixture,
    artifact_payload: Mapping[str, Any],
    *,
    root_path: Path | None,
    executors: Mapping[str, Any],
) -> dict[str, Any]:
    selected = _select_runtime_artifact(artifact_payload, fixture.selector)
    if selected["status"] != PASSED:
        return _fixture_result(
            fixture,
            status=selected["status"],
            failure_phase=selected["failurePhase"],
            artifact=selected.get("artifact"),
            adapter_contract=fixture.adapter_contract,
            diagnostics=selected.get("diagnostics", []),
        )

    artifact = selected["artifact"]
    artifact_path = _runtime_artifact_path(artifact, root_path=root_path)
    adapter_contract, contract_diagnostics = _runtime_adapter_contract_with_diagnostics(
        fixture, artifact
    )
    initial_request = RuntimeExecutionRequest(
        fixture=fixture,
        artifact=artifact,
        artifact_path=artifact_path,
        project_root=root_path,
        adapter_contract=adapter_contract,
        diagnostics=contract_diagnostics,
    )
    execution_plan = prepare_runtime_execution(initial_request)
    setup_diagnostics = list(execution_plan.diagnostics)
    if _runtime_diagnostics_have_errors(setup_diagnostics):
        return _fixture_result(
            fixture,
            status=RUNTIME_FAILED,
            failure_phase="runtime-setup",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            diagnostics=setup_diagnostics,
        )

    target = _normalize_target(
        str(artifact.get("target", fixture.selector.target or ""))
    )
    executor_key = _normalize_target(fixture.executor) if fixture.executor else target
    executor = executors.get(executor_key)
    if executor is None:
        return _fixture_result(
            fixture,
            status=UNAVAILABLE,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={"key": executor_key, "status": UNAVAILABLE},
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "note",
                    "project.runtime-verification.executor-unavailable",
                    f"No runtime executor is registered for {executor_key}.",
                    target=target,
                )
            ],
        )

    request = RuntimeExecutionRequest(
        fixture=fixture,
        artifact=artifact,
        artifact_path=artifact_path,
        project_root=root_path,
        adapter_contract=adapter_contract,
        execution_plan=execution_plan,
    )
    executor_name = getattr(executor, "name", executor.__class__.__name__)
    try:
        availability = _executor_availability(executor, request)
        execution = (
            _normalize_executor_result(executor.run(request))
            if availability.available
            else None
        )
    except RuntimeExecutorUnavailable as exc:
        return _fixture_result(
            fixture,
            status=UNAVAILABLE,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={
                "key": executor_key,
                "name": executor_name,
                "status": UNAVAILABLE,
            },
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "note",
                    "project.runtime-verification.executor-unavailable",
                    str(exc),
                    target=target,
                )
            ],
        )
    except RuntimeExecutorSkipped as exc:
        return _fixture_result(
            fixture,
            status=SKIPPED,
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={"key": executor_key, "name": executor_name, "status": SKIPPED},
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "note",
                    "project.runtime-verification.fixture-skipped",
                    str(exc),
                    target=target,
                )
            ],
        )
    except RuntimeExecutionError as exc:
        failure_phase = getattr(exc, "failure_phase", "runtime") or "runtime"
        diagnostic_code = (
            getattr(
                exc,
                "diagnostic_code",
                "project.runtime-verification.executor-failed",
            )
            or "project.runtime-verification.executor-failed"
        )
        error_details = dict(getattr(exc, "details", {}) or {})
        executor_details = (
            {"failurePhase": failure_phase, **error_details}
            if error_details
            else {"failurePhase": failure_phase}
        )
        return _fixture_result(
            fixture,
            status=RUNTIME_FAILED,
            failure_phase=failure_phase,
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={
                "key": executor_key,
                "name": executor_name,
                "status": RUNTIME_FAILED,
                "message": str(exc),
                "details": executor_details,
            },
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "error",
                    diagnostic_code,
                    str(exc),
                    target=target,
                    executorDetails=error_details or None,
                )
            ],
        )
    except Exception as exc:  # pragma: no cover - defensive boundary
        return _fixture_result(
            fixture,
            status=RUNTIME_FAILED,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={
                "key": executor_key,
                "name": executor_name,
                "status": RUNTIME_FAILED,
            },
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "error",
                    "project.runtime-verification.executor-exception",
                    f"Runtime executor raised {exc.__class__.__name__}: {exc}",
                    target=target,
                )
            ],
        )

    if execution is None:
        return _fixture_result(
            fixture,
            status=UNAVAILABLE,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor={
                "key": executor_key,
                "name": executor_name,
                "status": UNAVAILABLE,
                "message": availability.reason,
                "details": dict(availability.details),
            },
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "note",
                    "project.runtime-verification.executor-unavailable",
                    availability.reason
                    or f"Runtime executor is unavailable for {target}.",
                    target=target,
                )
            ],
        )

    normalized_status = execution.status.strip().lower()
    executor_payload = {
        "key": executor_key,
        "name": executor_name,
        "status": normalized_status,
    }
    if execution.message:
        executor_payload["message"] = execution.message
    if execution.details:
        executor_payload["details"] = dict(execution.details)

    if normalized_status in EXECUTOR_SKIPPED_STATUSES:
        return _fixture_result(
            fixture,
            status=SKIPPED,
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor=executor_payload,
            diagnostics=setup_diagnostics
            + _runtime_executor_status_diagnostics(
                SKIPPED, target=target, execution=execution
            ),
        )
    if normalized_status in EXECUTOR_UNAVAILABLE_STATUSES:
        return _fixture_result(
            fixture,
            status=UNAVAILABLE,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor=executor_payload,
            diagnostics=setup_diagnostics
            + _runtime_executor_status_diagnostics(
                UNAVAILABLE, target=target, execution=execution
            ),
        )
    if normalized_status in EXECUTOR_FAILED_STATUSES:
        return _fixture_result(
            fixture,
            status=RUNTIME_FAILED,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor=executor_payload,
            diagnostics=setup_diagnostics,
        )
    if normalized_status not in EXECUTOR_OK_STATUSES:
        return _fixture_result(
            fixture,
            status=RUNTIME_FAILED,
            failure_phase="runtime",
            artifact=artifact,
            adapter_contract=adapter_contract,
            runtime_execution=execution_plan,
            executor=executor_payload,
            diagnostics=setup_diagnostics
            + [
                _diagnostic(
                    "error",
                    "project.runtime-verification.executor-status-invalid",
                    f"Runtime executor returned unsupported status: {execution.status}",
                    target=target,
                )
            ],
        )

    comparisons = compare_runtime_outputs(
        fixture.expected_outputs,
        execution.outputs,
        default_tolerance=fixture.default_tolerance,
    )
    comparison_failed = any(
        comparison["status"] != PASSED for comparison in comparisons
    )
    comparison_diagnostics = (
        _runtime_comparison_diagnostics(comparisons, artifact)
        if comparison_failed
        else []
    )
    return _fixture_result(
        fixture,
        status=COMPARISON_FAILED if comparison_failed else PASSED,
        failure_phase="comparison" if comparison_failed else None,
        artifact=artifact,
        adapter_contract=adapter_contract,
        runtime_execution=execution_plan,
        executor=executor_payload,
        comparisons=comparisons,
        diagnostics=setup_diagnostics + comparison_diagnostics,
    )


def _select_runtime_artifact(
    payload: Mapping[str, Any], selector: RuntimeArtifactSelector
) -> dict[str, Any]:
    artifacts = [
        artifact
        for artifact in payload.get("artifacts", [])
        if isinstance(artifact, Mapping)
        and _selector_matches_artifact(selector, artifact)
    ]
    ready = [artifact for artifact in artifacts if not _artifact_failed(artifact)]
    if len(ready) == 1:
        return {"status": PASSED, "artifact": ready[0]}
    if len(ready) > 1:
        return {
            "status": TRANSLATION_FAILED,
            "failurePhase": "artifact-selection",
            "artifact": ready[0],
            "diagnostics": [
                _diagnostic(
                    "error",
                    "project.runtime-verification.artifact-ambiguous",
                    "Runtime fixture selector matched multiple translated artifacts.",
                )
            ],
        }
    if artifacts:
        failed = artifacts[0]
        return {
            "status": TRANSLATION_FAILED,
            "failurePhase": "translation",
            "artifact": failed,
            "diagnostics": [
                _diagnostic(
                    "error",
                    "project.runtime-verification.translation-failed",
                    str(
                        failed.get("error")
                        or "Selected artifact was not translated successfully."
                    ),
                    target=failed.get("target"),
                )
            ],
        }
    return {
        "status": TRANSLATION_FAILED,
        "failurePhase": "translation",
        "diagnostics": [
            _diagnostic(
                "error",
                "project.runtime-verification.artifact-missing",
                "Runtime fixture selector did not match a translated artifact.",
            )
        ],
    }


def _selector_matches_artifact(
    selector: RuntimeArtifactSelector, artifact: Mapping[str, Any]
) -> bool:
    if selector.artifact_id is not None and artifact.get("id") != selector.artifact_id:
        return False
    if selector.source is not None and artifact.get("source") != selector.source:
        return False
    if selector.target is not None:
        artifact_target = artifact.get("target")
        if not isinstance(artifact_target, str):
            return False
        if _normalize_target(artifact_target) != selector.target:
            return False
    if selector.variant is not None and artifact.get("variant") != selector.variant:
        return False
    if selector.stage is not None and artifact.get("stage") != selector.stage:
        return False
    if selector.path is not None:
        artifact_path = artifact.get("path", artifact.get("packagePath"))
        if artifact_path != selector.path:
            return False
    return True


def _artifact_failed(artifact: Mapping[str, Any]) -> bool:
    status = artifact.get("status")
    return isinstance(status, str) and status.strip().lower() in {
        "failed",
        TRANSLATION_FAILED,
    }


def _runtime_adapter_contract(
    fixture: RuntimeFixture, artifact: Mapping[str, Any]
) -> RuntimeAdapterContract:
    contract, _ = _runtime_adapter_contract_with_diagnostics(fixture, artifact)
    return contract


def _runtime_adapter_contract_with_diagnostics(
    fixture: RuntimeFixture, artifact: Mapping[str, Any]
) -> tuple[RuntimeAdapterContract, tuple[Mapping[str, Any], ...]]:
    artifact_contract = _runtime_adapter_contract_from_artifact(artifact)
    explicit_contract = fixture.adapter_contract
    contract_mode = _runtime_artifact_contract_mode(explicit_contract)
    if contract_mode not in {"merge", "replace"}:
        selection_contract = (
            artifact_contract
            if explicit_contract is None
            else _merge_runtime_adapter_contract(artifact_contract, explicit_contract)
        )
        diagnostic = _runtime_execution_diagnostic(
            "error",
            "project.runtime-verification.artifact-contract-mode-invalid",
            "Runtime fixture artifact contract mode must be merge or replace.",
            artifact,
            fixture=fixture.id,
            reasonKind="artifact-contract-mode-invalid",
            artifactContractMode=contract_mode,
            supportedArtifactContractModes=["merge", "replace"],
        )
        return selection_contract, (diagnostic,)

    replace_artifact_contract = (
        contract_mode == "replace" and explicit_contract is not None
    )
    selection_contract = (
        explicit_contract
        if replace_artifact_contract
        else (
            artifact_contract
            if explicit_contract is None
            else _merge_runtime_adapter_contract(artifact_contract, explicit_contract)
        )
    )
    selected_entry_point, selection_source = _runtime_selected_entry_point(
        fixture, selection_contract
    )
    candidate_contract = (
        selection_contract if replace_artifact_contract else artifact_contract
    )
    candidates = tuple(entry.name for entry in candidate_contract.entry_points)
    if selected_entry_point is None:
        if len(candidates) <= 1:
            return selection_contract, ()
        diagnostic = _runtime_entry_point_scope_diagnostic(
            "error",
            "project.runtime-verification.entry-point-selection-ambiguous",
            "Runtime fixture does not select one entry point from a multi-entry artifact.",
            fixture,
            artifact,
            selected_entry_point=None,
            candidates=candidates,
        )
        scoped_artifact = replace(
            artifact_contract,
            resource_bindings=(),
            specialization_constants=(),
            validation_hooks=(),
        )
        contract = (
            scoped_artifact
            if fixture.adapter_contract is None
            else _merge_runtime_adapter_contract(
                scoped_artifact, fixture.adapter_contract
            )
        )
        return contract, (diagnostic,)

    if candidates and selected_entry_point not in candidates:
        diagnostic = _runtime_entry_point_scope_diagnostic(
            "error",
            "project.runtime-verification.entry-point-missing",
            "Runtime fixture selected an entry point that is not present in the artifact contract.",
            fixture,
            artifact,
            selected_entry_point=selected_entry_point,
            candidates=candidates,
        )
        return selection_contract, (diagnostic,)

    scoped_artifact, diagnostics = _scope_runtime_adapter_contract(
        candidate_contract,
        fixture=fixture,
        artifact=artifact,
        selected_entry_point=selected_entry_point,
        selection_source=selection_source,
    )
    workgroup_diagnostic = _runtime_workgroup_size_contract_diagnostic(
        fixture,
        artifact,
        artifact_contract=artifact_contract,
        requested_contract=explicit_contract,
        selected_entry_point=selected_entry_point,
        selection_source=selection_source,
    )
    if workgroup_diagnostic is not None:
        diagnostics = (*diagnostics, workgroup_diagnostic)
    contract = (
        scoped_artifact
        if explicit_contract is None or replace_artifact_contract
        else _merge_runtime_adapter_contract(scoped_artifact, fixture.adapter_contract)
    )
    return (
        _select_runtime_contract_entry_point(
            contract,
            selected_entry_point=selected_entry_point,
            selection_source=selection_source,
        ),
        diagnostics,
    )


def _runtime_workgroup_size_contract_diagnostic(
    fixture: RuntimeFixture,
    artifact: Mapping[str, Any],
    *,
    artifact_contract: RuntimeAdapterContract,
    requested_contract: RuntimeAdapterContract | None,
    selected_entry_point: str,
    selection_source: str | None,
) -> dict[str, Any] | None:
    if requested_contract is None or requested_contract.dispatch is None:
        return None
    requested_size = requested_contract.dispatch.workgroup_size
    compiled_entry = next(
        (
            entry
            for entry in artifact_contract.entry_points
            if entry.name == selected_entry_point
        ),
        None,
    )
    if compiled_entry is None:
        return None
    compiled_size = compiled_entry.workgroup_size
    if not _runtime_concrete_positive_workgroup_size(
        requested_size
    ) or not _runtime_concrete_positive_workgroup_size(compiled_size):
        return None
    if tuple(requested_size) == tuple(compiled_size):
        return None
    compiled_entry_payload = compiled_entry.to_json()
    return _runtime_entry_point_scope_diagnostic(
        "error",
        "project.runtime-verification.workgroup-size-mismatch",
        "Runtime dispatch workgroup size does not match the selected compiled artifact entry.",
        fixture,
        artifact,
        selected_entry_point=selected_entry_point,
        candidates=tuple(entry.name for entry in artifact_contract.entry_points),
        reasonKind="workgroup-size-mismatch",
        requestedWorkgroupSize=list(requested_size),
        compiledWorkgroupSize=list(compiled_size),
        entryPointSelectionSource=selection_source,
        selectedEntryPointProvenance={
            "source": selection_source,
            "artifactEntry": compiled_entry_payload,
        },
    )


def _runtime_concrete_positive_workgroup_size(
    workgroup_size: Sequence[Any],
) -> bool:
    return bool(workgroup_size) and all(
        _is_positive_int_like(value) for value in workgroup_size
    )


def _runtime_artifact_contract_mode(
    contract: RuntimeAdapterContract | None,
) -> str:
    if contract is None:
        return "merge"
    value = contract.metadata.get("artifactContractMode", "merge")
    if not isinstance(value, str):
        return str(value)
    return value.strip().lower()


def _runtime_selected_entry_point(
    fixture: RuntimeFixture, contract: RuntimeAdapterContract
) -> tuple[str | None, str | None]:
    if fixture.entry_point is not None:
        return fixture.entry_point, "fixture.entryPoint"
    if contract.dispatch is not None and contract.dispatch.entry_point is not None:
        return contract.dispatch.entry_point, "runtimeAdapter.dispatch.entryPoint"
    if len(contract.entry_points) == 1:
        return contract.entry_points[0].name, "runtimeAdapter.entryPoints"
    return None, None


def _scope_runtime_adapter_contract(
    contract: RuntimeAdapterContract,
    *,
    fixture: RuntimeFixture,
    artifact: Mapping[str, Any],
    selected_entry_point: str,
    selection_source: str | None,
) -> tuple[RuntimeAdapterContract, tuple[Mapping[str, Any], ...]]:
    if len(contract.entry_points) <= 1:
        return (
            _select_runtime_contract_entry_point(
                contract,
                selected_entry_point=selected_entry_point,
                selection_source=selection_source,
            ),
            (),
        )

    resources, ambiguous_resources = _runtime_owned_contract_items(
        contract.resource_bindings, selected_entry_point
    )
    constants, ambiguous_constants = _runtime_owned_contract_items(
        contract.specialization_constants, selected_entry_point
    )
    hooks, ambiguous_hooks = _runtime_owned_contract_items(
        contract.validation_hooks, selected_entry_point
    )
    diagnostics: list[Mapping[str, Any]] = []
    if ambiguous_resources:
        diagnostics.append(
            _runtime_entry_point_scope_diagnostic(
                "warning",
                "project.runtime-verification.entry-point-resource-scope-ambiguous",
                "Artifact resource ownership cannot be proven for the selected entry point; ambiguous resources were excluded from the runtime contract.",
                fixture,
                artifact,
                selected_entry_point=selected_entry_point,
                candidates=tuple(entry.name for entry in contract.entry_points),
                ambiguousResources=[
                    _runtime_resource_binding_name(binding)
                    for binding in ambiguous_resources
                ],
            )
        )
    if ambiguous_constants:
        diagnostics.append(
            _runtime_entry_point_scope_diagnostic(
                "warning",
                "project.runtime-verification.entry-point-constant-scope-ambiguous",
                "Artifact constant ownership cannot be proven for the selected entry point; ambiguous constants were excluded from the runtime contract.",
                fixture,
                artifact,
                selected_entry_point=selected_entry_point,
                candidates=tuple(entry.name for entry in contract.entry_points),
                ambiguousConstants=[
                    _runtime_constant_name(constant) for constant in ambiguous_constants
                ],
            )
        )
    if ambiguous_hooks:
        diagnostics.append(
            _runtime_entry_point_scope_diagnostic(
                "warning",
                "project.runtime-verification.entry-point-validation-scope-ambiguous",
                "Artifact validation-hook ownership cannot be proven for the selected entry point; ambiguous hooks were excluded from the runtime contract.",
                fixture,
                artifact,
                selected_entry_point=selected_entry_point,
                candidates=tuple(entry.name for entry in contract.entry_points),
                ambiguousValidationHooks=[hook.name for hook in ambiguous_hooks],
            )
        )

    scoped = replace(
        contract,
        resource_bindings=resources,
        specialization_constants=constants,
        validation_hooks=hooks,
    )
    return (
        _select_runtime_contract_entry_point(
            scoped,
            selected_entry_point=selected_entry_point,
            selection_source=selection_source,
            ambiguous_counts={
                "resourceBindings": len(ambiguous_resources),
                "specializationConstants": len(ambiguous_constants),
                "validationHooks": len(ambiguous_hooks),
            },
        ),
        tuple(diagnostics),
    )


def _runtime_owned_contract_items(
    items: Sequence[Any], selected_entry_point: str
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    scoped: list[Any] = []
    ambiguous: list[Any] = []
    for item in items:
        metadata = getattr(item, "metadata", {})
        owners = _runtime_metadata_entry_points(metadata)
        if metadata.get("entryPointScope") == "unused":
            continue
        if not owners:
            ambiguous.append(item)
        elif selected_entry_point in owners:
            scoped.append(item)
    return tuple(scoped), tuple(ambiguous)


def _runtime_metadata_entry_points(metadata: Any) -> tuple[str, ...]:
    if not isinstance(metadata, Mapping):
        return ()
    names: list[str] = []
    for key in ("entryPoint", "entry_point"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            names.append(value.strip())
    for key in ("entryPoints", "entry_points"):
        value = metadata.get(key)
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            names.extend(
                item.strip() for item in value if isinstance(item, str) and item.strip()
            )
    return tuple(_dedupe_strings(names))


def _select_runtime_contract_entry_point(
    contract: RuntimeAdapterContract,
    *,
    selected_entry_point: str,
    selection_source: str | None,
    ambiguous_counts: Mapping[str, int] | None = None,
) -> RuntimeAdapterContract:
    entry_points = tuple(
        entry for entry in contract.entry_points if entry.name == selected_entry_point
    )
    dispatch = contract.dispatch
    selected = entry_points[0] if entry_points else None
    if dispatch is None:
        dispatch = RuntimeDispatchGeometry(
            entry_point=selected_entry_point,
            workgroup_size=(selected.workgroup_size if selected is not None else ()),
        )
    else:
        dispatch = replace(
            dispatch,
            entry_point=selected_entry_point,
            workgroup_size=(
                selected.workgroup_size
                if selected is not None and selected.workgroup_size
                else dispatch.workgroup_size
            ),
        )
    existing_scope = contract.metadata.get("entryPointScope")
    scope_metadata: dict[str, Any] = (
        dict(existing_scope) if isinstance(existing_scope, Mapping) else {}
    )
    scope_metadata.update(
        {
            "entryPoint": selected_entry_point,
            "status": "scoped",
        }
    )
    if selection_source is not None:
        scope_metadata["source"] = selection_source
    if ambiguous_counts is not None:
        scope_metadata["ambiguousCounts"] = dict(ambiguous_counts)
    return replace(
        contract,
        entry_points=entry_points,
        dispatch=dispatch,
        metadata={
            **dict(contract.metadata),
            "entryPointScope": scope_metadata,
        },
    )


def _runtime_entry_point_scope_diagnostic(
    severity: str,
    code: str,
    message: str,
    fixture: RuntimeFixture,
    artifact: Mapping[str, Any],
    *,
    selected_entry_point: str | None,
    candidates: Sequence[str],
    **context: Any,
) -> dict[str, Any]:
    return _runtime_execution_diagnostic(
        severity,
        code,
        message,
        artifact,
        fixture=fixture.id,
        artifactId=artifact.get("id"),
        entryPoint=selected_entry_point,
        selectedEntryPoint=selected_entry_point,
        entryPointCandidates=list(candidates),
        candidateEntryPoints=list(candidates),
        target=artifact.get("target"),
        **context,
    )


def _runtime_adapter_contract_from_artifact(
    artifact: Mapping[str, Any],
) -> RuntimeAdapterContract:
    explicit_contract = _parse_runtime_adapter_contract(
        artifact.get("runtimeAdapter", artifact.get("adapterContract")),
        field_name="artifact.runtimeAdapter",
    )
    host_interface = (
        artifact.get("hostInterface")
        if isinstance(artifact.get("hostInterface"), Mapping)
        else {}
    )
    entry_point_records = _runtime_record_sequence(artifact.get("entryPoints"))
    if not entry_point_records and isinstance(host_interface, Mapping):
        entry_point_records = _runtime_record_sequence(
            host_interface.get("entryPoints")
        )
    resource_records = _runtime_record_sequence(artifact.get("resourceBindings"))
    if not resource_records and isinstance(host_interface, Mapping):
        resource_records = _runtime_record_sequence(host_interface.get("resources"))
    entry_points = tuple(
        _parse_runtime_entry_point(
            entry_point, field_name=f"artifact.entryPoints[{index}]"
        )
        for index, entry_point in enumerate(entry_point_records)
        if isinstance(entry_point, Mapping)
    )
    resource_bindings = tuple(
        _parse_runtime_resource_binding(
            binding, field_name=f"artifact.resourceBindings[{index}]"
        )
        for index, binding in enumerate(resource_records)
        if isinstance(binding, Mapping)
    )
    specialization_records = list(
        _runtime_record_sequence(artifact.get("specializationConstants"))
    )
    if not specialization_records and isinstance(host_interface, Mapping):
        specialization_records = list(
            _runtime_record_sequence(host_interface.get("specializationConstants"))
        )
    if not specialization_records and isinstance(host_interface, Mapping):
        specialization_records = [
            constant
            for constant in _runtime_record_sequence(host_interface.get("constants"))
            if isinstance(constant, Mapping)
            and str(constant.get("kind", "")).lower()
            in {"function-constant", "specialization-constant"}
        ]
    artifact_payload = {
        "specializationConstants": specialization_records,
        "functionConstants": artifact.get("functionConstants", []),
    }
    manifest_contract = RuntimeAdapterContract(
        entry_points=entry_points,
        resource_bindings=resource_bindings,
        specialization_constants=_parse_runtime_specialization_constants(
            artifact_payload, field_name="artifact"
        ),
        dispatch=_runtime_dispatch_geometry_from_artifact(artifact),
        validation_hooks=tuple(
            _parse_runtime_validation_hook(
                hook, field_name=f"artifact.validationHooks[{index}]"
            )
            for index, hook in enumerate(
                _runtime_record_sequence(artifact.get("validationHooks"))
            )
            if isinstance(hook, Mapping)
        ),
    )
    if explicit_contract is None:
        return manifest_contract
    return _merge_runtime_adapter_contract(manifest_contract, explicit_contract)


def _runtime_dispatch_geometry_from_artifact(
    artifact: Mapping[str, Any],
) -> RuntimeDispatchGeometry | None:
    dispatch = artifact.get("dispatch")
    if not isinstance(dispatch, Mapping):
        return _runtime_dispatch_geometry_from_host_interface(artifact)
    # The artifact manifest counts reflected entries here. An empty summary
    # supplies no geometry. A dispatch supplied by a fixture still can.
    if (
        dispatch.get("status") in ("unavailable", "not-applicable")
        and dispatch.get("workgroups") == []
        and type(dispatch.get("workgroupCount")) is int
        and dispatch["workgroupCount"] == 0
        and dispatch.keys() <= {"status", "workgroups", "workgroupCount", "diagnostics"}
    ):
        return None
    for index, workgroup in enumerate(
        _runtime_record_sequence(dispatch.get("workgroups"))
    ):
        if not isinstance(workgroup, Mapping):
            continue
        metadata = {}
        for field_name in ("stage", "source", "executionConfig"):
            if field_name in workgroup:
                metadata[field_name] = workgroup[field_name]
        if "status" in dispatch:
            metadata["status"] = dispatch["status"]
        return _parse_runtime_dispatch_geometry(
            {
                "entryPoint": workgroup.get("entryPoint"),
                "workgroupSize": workgroup.get("workgroupSize"),
                "metadata": metadata,
            },
            field_name=f"artifact.dispatch.workgroups[{index}]",
        )
    if any(
        key in dispatch
        for key in (
            "entryPoint",
            "workgroupSize",
            "workgroupCount",
            "globalSize",
            "gridSize",
            "threadGridSize",
        )
    ):
        return _parse_runtime_dispatch_geometry(
            dispatch, field_name="artifact.dispatch"
        )
    return None


def _runtime_dispatch_geometry_from_host_interface(
    artifact: Mapping[str, Any],
) -> RuntimeDispatchGeometry | None:
    host_interface = artifact.get("hostInterface")
    if not isinstance(host_interface, Mapping):
        return None
    for index, entry_point in enumerate(
        _runtime_record_sequence(host_interface.get("entryPoints"))
    ):
        if (
            not isinstance(entry_point, Mapping)
            or entry_point.get("stage") != "compute"
        ):
            continue
        execution_config = entry_point.get("executionConfig")
        execution_config = (
            dict(execution_config) if isinstance(execution_config, Mapping) else {}
        )
        workgroup_size = _runtime_host_interface_workgroup_size(execution_config)
        payload: dict[str, Any] = {
            "entryPoint": entry_point.get("name"),
            "metadata": {
                "source": "hostInterface.entryPoints",
                "status": host_interface.get("status"),
                "entryPointIndex": index,
                "executionConfig": execution_config,
            },
        }
        if workgroup_size:
            payload["workgroupSize"] = workgroup_size
        return _parse_runtime_dispatch_geometry(
            payload, field_name=f"artifact.hostInterface.entryPoints[{index}]"
        )
    return None


def _runtime_host_interface_workgroup_size(
    execution_config: Mapping[str, Any],
) -> list[Any]:
    for field_name in ("workgroupSize", "workgroup_size", "numthreads", "local_size"):
        value = execution_config.get(field_name)
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return list(value)
    local_size_fields = ("local_size_x", "local_size_y", "local_size_z")
    if any(field_name in execution_config for field_name in local_size_fields):
        return [execution_config.get(field_name, 1) for field_name in local_size_fields]
    return []


def _merge_runtime_adapter_contract(
    base: RuntimeAdapterContract, override: RuntimeAdapterContract
) -> RuntimeAdapterContract:
    return RuntimeAdapterContract(
        contract_id=override.contract_id or base.contract_id,
        entry_points=_merge_runtime_contract_items(
            base.entry_points,
            override.entry_points,
            key=lambda item: (item.name, item.stage),
        ),
        resource_bindings=_merge_runtime_resource_bindings(
            base.resource_bindings, override.resource_bindings
        ),
        specialization_constants=_merge_runtime_contract_items(
            base.specialization_constants,
            override.specialization_constants,
            key=lambda item: (
                ("id", item.constant_id)
                if item.constant_id is not None
                else ("name", item.name)
            ),
        ),
        dispatch=_merge_runtime_dispatch(base.dispatch, override.dispatch),
        validation_hooks=_merge_runtime_contract_items(
            base.validation_hooks,
            override.validation_hooks,
            key=lambda item: (item.phase, item.name),
        ),
        metadata={**dict(base.metadata), **dict(override.metadata)},
    )


def _merge_runtime_contract_items(
    base: tuple[Any, ...], override: tuple[Any, ...], *, key: Any
) -> tuple[Any, ...]:
    if not base:
        return override
    if not override:
        return base
    result = list(base)
    positions = {key(item): index for index, item in enumerate(result)}
    for item in override:
        item_key = key(item)
        if item_key in positions:
            result[positions[item_key]] = item
        else:
            positions[item_key] = len(result)
            result.append(item)
    return tuple(result)


def _runtime_resource_binding_key(binding: RuntimeResourceBinding) -> Any:
    if binding.binding_id is not None:
        return ("id", binding.binding_id)
    if binding.name is not None:
        return ("name", binding.name)
    return ("binding", binding.set, binding.binding, binding.index)


def _merge_runtime_resource_bindings(
    base: tuple[RuntimeResourceBinding, ...],
    override: tuple[RuntimeResourceBinding, ...],
) -> tuple[RuntimeResourceBinding, ...]:
    if not base:
        return override
    if not override:
        return base
    result = list(base)
    for item in override:
        position = next(
            (
                index
                for index, existing in enumerate(result)
                if _runtime_resource_bindings_match(existing, item)
            ),
            None,
        )
        if position is None:
            result.append(item)
        else:
            result[position] = _merge_runtime_resource_binding(result[position], item)
    return tuple(result)


def _runtime_resource_bindings_match(
    base: RuntimeResourceBinding, override: RuntimeResourceBinding
) -> bool:
    if base.binding_id is not None and override.binding_id is not None:
        return base.binding_id == override.binding_id
    if base.name is not None and override.name is not None:
        return base.name == override.name
    return _runtime_resource_binding_key(base) == _runtime_resource_binding_key(
        override
    )


def _merge_runtime_resource_binding(
    base: RuntimeResourceBinding, override: RuntimeResourceBinding
) -> RuntimeResourceBinding:
    def selected(override_value: Any, base_value: Any) -> Any:
        return base_value if override_value is None else override_value

    return RuntimeResourceBinding(
        binding_id=selected(override.binding_id, base.binding_id),
        name=selected(override.name, base.name),
        kind=selected(override.kind, base.kind),
        type_name=selected(override.type_name, base.type_name),
        set=selected(override.set, base.set),
        binding=selected(override.binding, base.binding),
        index=selected(override.index, base.index),
        access=selected(override.access, base.access),
        value=selected(override.value, base.value),
        metadata={**dict(base.metadata), **dict(override.metadata)},
    )


def _merge_runtime_dispatch(
    base: RuntimeDispatchGeometry | None, override: RuntimeDispatchGeometry | None
) -> RuntimeDispatchGeometry | None:
    if base is None:
        return override
    if override is None:
        return base
    return RuntimeDispatchGeometry(
        entry_point=override.entry_point or base.entry_point,
        workgroup_size=override.workgroup_size or base.workgroup_size,
        workgroup_count=override.workgroup_count or base.workgroup_count,
        global_size=override.global_size or base.global_size,
        grid_size=override.grid_size or base.grid_size,
        thread_grid_size=override.thread_grid_size or base.thread_grid_size,
        metadata={**dict(base.metadata), **dict(override.metadata)},
    )


def _runtime_record_sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return ()


def _runtime_artifact_path(
    artifact: Mapping[str, Any], *, root_path: Path | None
) -> Path | None:
    path_value = artifact.get("packagePath", artifact.get("path"))
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    path = Path(path_value)
    if not path.is_absolute() and root_path is not None:
        path = root_path / path
    return path.resolve()


def _runtime_execution_steps_from_artifact(
    artifact: Mapping[str, Any],
    *,
    artifact_path: Path | None,
    phase: str,
    keys: Sequence[str],
    fallback_action: str,
) -> tuple[RuntimeExecutionStep, ...]:
    steps: list[RuntimeExecutionStep] = []
    for key in keys:
        for index, record in enumerate(_runtime_record_sequence(artifact.get(key))):
            if not isinstance(record, Mapping):
                continue
            steps.append(
                _runtime_execution_step_from_record(
                    record,
                    phase=phase,
                    fallback_action=key,
                    artifact_path=artifact_path,
                    index=index,
                )
            )
    if steps:
        return tuple(steps)
    return (
        RuntimeExecutionStep(
            phase=phase,
            action=fallback_action,
            artifact_path=str(artifact_path) if artifact_path is not None else None,
            details=_runtime_step_fallback_details(artifact),
        ),
    )


def _runtime_execution_step_from_record(
    record: Mapping[str, Any],
    *,
    phase: str,
    fallback_action: str,
    artifact_path: Path | None,
    index: int,
) -> RuntimeExecutionStep:
    action = (
        _optional_runtime_step_text(record.get("action"))
        or _optional_runtime_step_text(record.get("kind"))
        or _optional_runtime_step_text(record.get("tool"))
        or fallback_action
    )
    command = record.get("command")
    command_items: tuple[str, ...] = ()
    if isinstance(command, Sequence) and not isinstance(
        command, (str, bytes, bytearray)
    ):
        command_items = tuple(str(item) for item in command)
    elif command is not None:
        command_items = (str(command),)
    details = {
        key: value
        for key, value in record.items()
        if key not in {"action", "kind", "tool", "command", "status", "diagnostics"}
    }
    details.setdefault("index", index)
    status = _optional_runtime_step_text(record.get("status")) or "planned"
    diagnostics = tuple(
        dict(diagnostic)
        for diagnostic in _runtime_record_sequence(record.get("diagnostics"))
        if isinstance(diagnostic, Mapping)
    )
    return RuntimeExecutionStep(
        phase=phase,
        action=action,
        status=status,
        command=command_items,
        artifact_path=str(artifact_path) if artifact_path is not None else None,
        details=details,
        diagnostics=diagnostics,
    )


def _optional_runtime_step_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _runtime_step_fallback_details(artifact: Mapping[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for key in ("id", "source", "target", "stage", "variant", "path", "packagePath"):
        if key in artifact:
            details[key] = artifact[key]
    return details


def _runtime_bound_resources(
    fixture: RuntimeFixture,
    contract: RuntimeAdapterContract,
    artifact: Mapping[str, Any],
) -> tuple[tuple[RuntimeBoundResource, ...], list[dict[str, Any]]]:
    input_values, output_values = _runtime_fixture_values_by_name(fixture)
    defaults = constant_memory.defaults(artifact)
    bindings: list[RuntimeBoundResource] = []
    diagnostics: list[dict[str, Any]] = []
    for binding in contract.resource_bindings:
        default = constant_memory.for_binding(defaults, artifact.get("target"), binding)
        initial_value, _ = _runtime_resource_value(
            binding, input_values, symbol=default["name"] if default else None
        )
        expected_output, _ = _runtime_resource_value(binding, output_values)
        access = _runtime_resource_access(binding.access)
        if access == "read":
            value, source = initial_value, "input"
            if default and value is None:
                initial_value = value = RuntimeValue(
                    name=default["name"],
                    dtype=default["dtype"],
                    shape=(1,),
                    values=[default["value"]],
                )
                source = "constant-memory-default"
        elif access == "write":
            value, source = expected_output, "expectedOutput"
        elif access == "read_write":
            value = initial_value or expected_output
            source = "input" if initial_value is not None else "expectedOutput"
        else:
            value = initial_value or expected_output
            source = "input" if initial_value is not None else "expectedOutput"

        binding_diagnostics: list[dict[str, Any]] = []
        if (
            default
            and source == "input"
            and (
                _runtime_compatible_dtype(value.dtype) != default["dtype"]
                or value.shape not in ((), (1,))
                or len(flatten_values(value.values)) != 1
            )
        ):
            diagnostic = _runtime_execution_diagnostic(
                "error",
                "project.runtime-verification.resource-value-incompatible",
                f"Constant memory '{default['name']}' needs one {default['dtype']} value.",
                artifact,
                resource=_runtime_resource_binding_name(binding),
                binding=binding.to_json(),
            )
            diagnostics.append(diagnostic)
            binding_diagnostics.append(diagnostic)
        allocation, allocation_mismatches = _runtime_resource_allocation_view(
            binding,
            initial_value=initial_value,
            expected_output=expected_output,
        )
        if allocation_mismatches:
            diagnostic = _runtime_execution_diagnostic(
                "error",
                "project.runtime-verification.resource-allocation-incompatible",
                "Runtime fixture allocation views are incompatible with the resource binding contract.",
                artifact,
                resource=_runtime_resource_binding_name(binding),
                binding=binding.to_json(),
                allocation=allocation.to_json(),
                mismatches=allocation_mismatches,
            )
            diagnostics.append(diagnostic)
            binding_diagnostics.append(diagnostic)
        if access == "read_write" and expected_output is None:
            diagnostic = _runtime_execution_diagnostic(
                "error" if _runtime_resource_required(binding) else "warning",
                "project.runtime-verification.resource-output-unbound",
                "Runtime fixture does not provide an expected output for a read-write resource binding.",
                artifact,
                resource=_runtime_resource_binding_name(binding),
                binding=binding.to_json(),
            )
            diagnostics.append(diagnostic)
            binding_diagnostics.append(diagnostic)
        if (
            access == "read_write"
            and initial_value is not None
            and expected_output is not None
        ):
            mismatches = _runtime_resource_value_mismatches(
                binding, initial_value, expected_output
            )
            if mismatches:
                diagnostic = _runtime_execution_diagnostic(
                    "error",
                    "project.runtime-verification.resource-value-incompatible",
                    "Runtime fixture initialization and expected output are incompatible for a read-write resource binding.",
                    artifact,
                    resource=_runtime_resource_binding_name(binding),
                    binding=binding.to_json(),
                    mismatches=mismatches,
                )
                diagnostics.append(diagnostic)
                binding_diagnostics.append(diagnostic)
        if value is not None:
            bindings.append(
                RuntimeBoundResource(
                    binding=binding,
                    value=value,
                    source=source,
                    initial_value=(initial_value if access == "read_write" else None),
                    expected_output=(
                        expected_output
                        if access in {"write", "read_write"}
                        or source == "expectedOutput"
                        else None
                    ),
                    allocation=allocation,
                    status="invalid" if binding_diagnostics else "bound",
                    diagnostics=tuple(binding_diagnostics),
                )
            )
            continue
        diagnostic = _runtime_execution_diagnostic(
            "error" if _runtime_resource_required(binding) else "warning",
            "project.runtime-verification.resource-unbound",
            "Runtime fixture does not provide a value for a required resource binding.",
            artifact,
            resource=_runtime_resource_binding_name(binding),
            binding=binding.to_json(),
        )
        diagnostics.append(diagnostic)
        bindings.append(
            RuntimeBoundResource(
                binding=binding,
                allocation=allocation,
                status="missing",
                diagnostics=(diagnostic,),
            )
        )
    validated_bindings, allocation_diagnostics = _validate_runtime_allocations(
        bindings,
        artifact,
    )
    diagnostics.extend(allocation_diagnostics)
    return validated_bindings, diagnostics


def _runtime_fixture_values_by_name(
    fixture: RuntimeFixture,
) -> tuple[
    dict[str, tuple[RuntimeValue, str]],
    dict[str, tuple[RuntimeValue, str]],
]:
    def indexed(
        runtime_values: Sequence[RuntimeValue], source: str
    ) -> dict[str, tuple[RuntimeValue, str]]:
        values: dict[str, tuple[RuntimeValue, str]] = {}
        for value in runtime_values:
            values[value.name] = (value, source)
            for alias in _runtime_value_aliases(value):
                values.setdefault(alias, (value, source))
        return values

    return indexed(fixture.inputs, "input"), indexed(
        fixture.expected_outputs, "expectedOutput"
    )


_RUNTIME_SCALAR_BYTE_SIZES = {
    "bfloat16": 2,
    "bool": 1,
    "float16": 2,
    "half": 2,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
    "uint16": 2,
    "uint32": 4,
    "uint64": 8,
    "float32": 4,
    "float64": 8,
}


def _runtime_resource_allocation_view(
    binding: RuntimeResourceBinding,
    *,
    initial_value: RuntimeValue | None,
    expected_output: RuntimeValue | None,
) -> tuple[RuntimeAllocationView, list[dict[str, Any]]]:
    values = tuple(
        value for value in (initial_value, expected_output) if value is not None
    )
    explicit = tuple(
        (value, value.allocation) for value in values if value.allocation is not None
    )
    mismatches: list[dict[str, Any]] = []
    default_id = _runtime_default_allocation_id(binding)
    selected = explicit[0][1] if explicit else None
    allocation_id = selected.allocation_id if selected is not None else default_id
    if not isinstance(allocation_id, str) or not allocation_id.strip():
        mismatches.append({"field": "id", "value": allocation_id, "reason": "invalid"})
        allocation_id = default_id
    else:
        allocation_id = allocation_id.strip()

    byte_offset = selected.byte_offset if selected is not None else 0
    byte_length = selected.byte_length if selected is not None else None
    allocation_byte_length = (
        selected.allocation_byte_length if selected is not None else None
    )
    for value, view in explicit[1:]:
        comparisons = (
            ("id", allocation_id, view.allocation_id),
            ("byteOffset", byte_offset, view.byte_offset),
        )
        for field_name, first, current in comparisons:
            if first != current:
                mismatches.append(
                    {
                        "field": field_name,
                        "value": value.name,
                        "first": first,
                        "current": current,
                    }
                )
        if view.byte_length is not None:
            if byte_length is None:
                byte_length = view.byte_length
            elif byte_length != view.byte_length:
                mismatches.append(
                    {
                        "field": "byteLength",
                        "value": value.name,
                        "first": byte_length,
                        "current": view.byte_length,
                    }
                )
        if view.allocation_byte_length is not None:
            if allocation_byte_length is None:
                allocation_byte_length = view.allocation_byte_length
            elif allocation_byte_length != view.allocation_byte_length:
                mismatches.append(
                    {
                        "field": "allocationByteLength",
                        "value": value.name,
                        "first": allocation_byte_length,
                        "current": view.allocation_byte_length,
                    }
                )

    for field_name, field_value in (
        ("byteOffset", byte_offset),
        ("byteLength", byte_length),
        ("allocationByteLength", allocation_byte_length),
    ):
        if field_value is None and field_name != "byteOffset":
            continue
        if (
            not isinstance(field_value, int)
            or isinstance(field_value, bool)
            or field_value < 0
            or (field_name != "byteOffset" and field_value == 0)
        ):
            mismatches.append(
                {"field": field_name, "value": field_value, "reason": "invalid"}
            )
            if field_name == "byteOffset":
                byte_offset = 0
            elif field_name == "byteLength":
                byte_length = None
            else:
                allocation_byte_length = None

    inferred_lengths = []
    for value in values:
        inferred = _runtime_value_physical_byte_length(value, binding)
        if inferred is None:
            continue
        inferred_lengths.append(inferred)
        view = value.allocation
        if (
            view is not None
            and view.byte_length is not None
            and view.byte_length != inferred
        ):
            mismatches.append(
                {
                    "field": "byteLength",
                    "value": value.name,
                    "declared": view.byte_length,
                    "required": inferred,
                }
            )
    if byte_length is None and inferred_lengths:
        byte_length = max(inferred_lengths)
    return (
        RuntimeAllocationView(
            allocation_id=allocation_id,
            byte_offset=byte_offset,
            byte_length=byte_length,
            allocation_byte_length=allocation_byte_length,
        ),
        mismatches,
    )


def _runtime_default_allocation_id(binding: RuntimeResourceBinding) -> str:
    coordinates = ":".join(
        str(value) if value is not None else "-"
        for value in (binding.set, binding.binding, binding.index)
    )
    name = _runtime_resource_binding_name(binding) or "resource"
    return f"binding:{coordinates}:{name}"


def _runtime_value_physical_byte_length(
    value: RuntimeValue,
    binding: RuntimeResourceBinding,
) -> int | None:
    shape = value.shape or _infer_shape(value.values)
    if shape:
        element_count = math.prod(shape)
    elif value.values is not None:
        element_count = len(_flatten_values(value.values))
    else:
        return None
    layout = _runtime_scalar_layout_signature(value.metadata)
    if not layout:
        layout = _runtime_scalar_layout_signature(binding.metadata)
    struct_members = layout.get("structMembers")
    if "structMembers" in layout and "payloadEncoding" in layout:
        try:
            stride = validate_storage_record_layout(layout)
        except ValueError:
            return None
        if (
            _runtime_compatible_dtype(value.dtype) != "uint32"
            or element_count * 4 % stride
        ):
            return None
        return element_count * 4
    is_struct = "structMembers" in layout or "componentCount" in layout
    vector_width = (
        layout.get("componentCount") if is_struct else layout.get("vectorWidth", 1)
    )
    if (
        not isinstance(vector_width, int)
        or isinstance(vector_width, bool)
        or vector_width < 1
        or vector_width > (64 if is_struct else 4)
        or element_count % vector_width
        or (
            is_struct
            and (
                not isinstance(struct_members, list)
                or len(struct_members) != vector_width
                or "vectorWidth" in layout
            )
        )
    ):
        return None
    stride = layout.get("elementStrideBytes")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
        dtype = _runtime_compatible_dtype(value.dtype)
        stride = _RUNTIME_SCALAR_BYTE_SIZES.get(dtype or "")
    if stride is None:
        return None
    byte_length = (element_count // vector_width) * stride
    block_size = layout.get("blockSizeBytes")
    if (
        isinstance(block_size, int)
        and not isinstance(block_size, bool)
        and block_size > byte_length
        and str(binding.kind or "").strip().lower() in {"constant-buffer", "uniform"}
    ):
        return block_size
    return byte_length


def _runtime_value_alignment(
    resource: RuntimeBoundResource,
) -> int | None:
    value = resource.initial_value or resource.expected_output or resource.value
    if value is None:
        return None
    layout = _runtime_scalar_layout_signature(value.metadata)
    if not layout:
        layout = _runtime_scalar_layout_signature(resource.binding.metadata)
    alignment = layout.get("alignmentBytes")
    if isinstance(alignment, int) and not isinstance(alignment, bool) and alignment > 0:
        return alignment
    return _RUNTIME_SCALAR_BYTE_SIZES.get(_runtime_compatible_dtype(value.dtype) or "")


def _validate_runtime_allocations(
    bindings: Sequence[RuntimeBoundResource],
    artifact: Mapping[str, Any],
) -> tuple[tuple[RuntimeBoundResource, ...], list[dict[str, Any]]]:
    groups: dict[str, list[int]] = {}
    for index, resource in enumerate(bindings):
        if resource.allocation is not None:
            groups.setdefault(resource.allocation.allocation_id, []).append(index)

    updated = list(bindings)
    diagnostics: list[dict[str, Any]] = []
    binding_diagnostics: dict[int, list[dict[str, Any]]] = {}

    def record(indices: Sequence[int], diagnostic: dict[str, Any]) -> None:
        diagnostics.append(diagnostic)
        for index in indices:
            binding_diagnostics.setdefault(index, []).append(diagnostic)

    for allocation_id, indices in groups.items():
        resources = [updated[index] for index in indices]
        declared_sizes = {
            resource.allocation.allocation_byte_length
            for resource in resources
            if resource.allocation is not None
            and resource.allocation.allocation_byte_length is not None
        }
        required_size = max(
            (
                resource.allocation.byte_offset + resource.allocation.byte_length
                for resource in resources
                if resource.allocation is not None
                and resource.allocation.byte_length is not None
            ),
            default=0,
        )
        if len(declared_sizes) > 1:
            record(
                indices,
                _runtime_execution_diagnostic(
                    "error",
                    "project.runtime-verification.resource-allocation-size-conflict",
                    "Resource views declare conflicting sizes for one native allocation.",
                    artifact,
                    allocationId=allocation_id,
                    allocationByteLengths=sorted(declared_sizes),
                    views=[
                        _runtime_allocation_binding_payload(item) for item in resources
                    ],
                    targetConstraint="allocation-size-consistency",
                ),
            )
        allocation_size = (
            max(declared_sizes)
            if declared_sizes
            else (required_size if required_size > 0 else None)
        )
        for index in indices:
            resource = updated[index]
            view = resource.allocation
            if view is None:
                continue
            if (
                allocation_size is not None
                and view.allocation_byte_length != allocation_size
            ):
                updated[index] = replace(
                    resource,
                    allocation=replace(view, allocation_byte_length=allocation_size),
                )
                resource = updated[index]
                view = resource.allocation
            if view is None:
                continue
            layout = resource.binding.metadata.get("scalarLayout", {})
            if isinstance(layout, Mapping) and "minimumBindingSizeBytes" in layout:
                minimum = layout["minimumBindingSizeBytes"]
                value = (
                    resource.initial_value or resource.expected_output or resource.value
                )
                value_bytes = (
                    _runtime_value_physical_byte_length(
                        replace(value, metadata={}), resource.binding
                    )
                    if value is not None
                    else None
                )
                if not valid_minimum_binding_size(minimum):
                    record(
                        (index,),
                        _runtime_execution_diagnostic(
                            "error",
                            "project.runtime-verification.resource-minimum-binding-size-invalid",
                            "Minimum binding size must be a positive signed 64-bit byte count.",
                            artifact,
                            binding=_runtime_allocation_binding_payload(resource),
                            minimumBindingSizeBytes=minimum,
                        ),
                    )
                elif (
                    view.byte_length is None
                    or view.byte_length < minimum
                    or value_bytes is None
                    or value_bytes < minimum
                ):
                    record(
                        (index,),
                        _runtime_execution_diagnostic(
                            "error",
                            "project.runtime-verification.resource-view-too-small",
                            "Bound resource view is smaller than its proven minimum footprint.",
                            artifact,
                            binding=_runtime_allocation_binding_payload(resource),
                            byteLength=view.byte_length,
                            valueByteLength=value_bytes,
                            minimumBindingSizeBytes=minimum,
                            targetConstraint="minimum-binding-size",
                        ),
                    )
            if view.byte_length is not None and allocation_size is not None:
                end = view.byte_offset + view.byte_length
                if end > allocation_size:
                    record(
                        (index,),
                        _runtime_execution_diagnostic(
                            "error",
                            "project.runtime-verification.resource-allocation-view-out-of-bounds",
                            "Resource view exceeds its declared native allocation.",
                            artifact,
                            allocationId=allocation_id,
                            binding=_runtime_allocation_binding_payload(resource),
                            byteRange=[view.byte_offset, end],
                            allocationByteLength=allocation_size,
                            targetConstraint="allocation-bounds",
                        ),
                    )
            alignment = _runtime_value_alignment(resource)
            if alignment is not None and view.byte_offset % alignment:
                record(
                    (index,),
                    _runtime_execution_diagnostic(
                        "error",
                        "project.runtime-verification.resource-allocation-view-misaligned",
                        "Resource view offset does not satisfy its physical alignment.",
                        artifact,
                        allocationId=allocation_id,
                        binding=_runtime_allocation_binding_payload(resource),
                        byteOffset=view.byte_offset,
                        alignmentBytes=alignment,
                        targetConstraint="view-offset-alignment",
                    ),
                )

        for left_position, left_index in enumerate(indices):
            left = updated[left_index]
            for right_index in indices[left_position + 1 :]:
                right = updated[right_index]
                if not _runtime_allocation_views_overlap(left, right):
                    continue
                if _runtime_allocation_layout_signature(
                    left
                ) != _runtime_allocation_layout_signature(right):
                    record(
                        (left_index, right_index),
                        _runtime_execution_diagnostic(
                            "error",
                            "project.runtime-verification.resource-allocation-layout-incompatible",
                            "Overlapping resource views require compatible physical layouts.",
                            artifact,
                            allocationId=allocation_id,
                            views=[
                                _runtime_allocation_binding_payload(left),
                                _runtime_allocation_binding_payload(right),
                            ],
                            targetConstraint="overlapping-view-layout",
                        ),
                    )
                if _runtime_resource_is_writable(
                    left
                ) and _runtime_resource_is_writable(right):
                    record(
                        (left_index, right_index),
                        _runtime_execution_diagnostic(
                            "error",
                            "project.runtime-verification.resource-allocation-write-conflict",
                            "Overlapping writable resource views require an explicit synchronization plan.",
                            artifact,
                            allocationId=allocation_id,
                            views=[
                                _runtime_allocation_binding_payload(left),
                                _runtime_allocation_binding_payload(right),
                            ],
                            targetConstraint="overlapping-writable-views",
                        ),
                    )

    for index, extra in binding_diagnostics.items():
        resource = updated[index]
        updated[index] = replace(
            resource,
            status="invalid",
            diagnostics=tuple((*resource.diagnostics, *extra)),
        )
    return tuple(updated), diagnostics


def _runtime_allocation_views_overlap(
    left: RuntimeBoundResource,
    right: RuntimeBoundResource,
) -> bool:
    if left.allocation is None or right.allocation is None:
        return False
    if left.allocation.byte_length is None or right.allocation.byte_length is None:
        return False
    left_start = left.allocation.byte_offset
    left_end = left_start + left.allocation.byte_length
    right_start = right.allocation.byte_offset
    right_end = right_start + right.allocation.byte_length
    return left_start < right_end and right_start < left_end


def _runtime_allocation_layout_signature(
    resource: RuntimeBoundResource,
) -> tuple[Any, ...]:
    value = resource.initial_value or resource.expected_output or resource.value
    dtype = _runtime_compatible_dtype(value.dtype) if value is not None else None
    layout = _runtime_scalar_layout_signature(resource.binding.metadata)
    if value is not None:
        layout = _runtime_scalar_layout_signature(value.metadata) or layout
    return dtype, json.dumps(layout, sort_keys=True, separators=(",", ":"))


def _runtime_resource_is_writable(resource: RuntimeBoundResource) -> bool:
    access = _runtime_resource_access(resource.binding.access)
    if access in {"write", "read_write"}:
        return True
    return resource.expected_output is not None or resource.source == "expectedOutput"


def _runtime_allocation_binding_payload(
    resource: RuntimeBoundResource,
) -> dict[str, Any]:
    payload = {
        "name": _runtime_resource_binding_name(resource.binding),
        "access": _runtime_resource_access(resource.binding.access),
        "coordinates": {
            "set": resource.binding.set,
            "binding": resource.binding.binding,
            "index": resource.binding.index,
        },
    }
    if resource.allocation is not None:
        payload["byteOffset"] = resource.allocation.byte_offset
        payload["byteLength"] = resource.allocation.byte_length
    return payload


def _runtime_resource_access(value: str | None) -> str | None:
    normalized = str(value or "").strip().lower().replace("-", "_")
    if normalized in {"readonly", "read_only"}:
        return "read"
    if normalized in {"writeonly", "write_only"}:
        return "write"
    if normalized in {"readwrite", "rw"}:
        return "read_write"
    return normalized or None


def _runtime_resource_value_mismatches(
    binding: RuntimeResourceBinding,
    initial_value: RuntimeValue,
    expected_output: RuntimeValue,
) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    initial_kind = str(initial_value.kind).strip().lower().replace("_", "-")
    expected_kind = str(expected_output.kind).strip().lower().replace("_", "-")
    if initial_kind != expected_kind:
        mismatches.append(
            {
                "field": "kind",
                "initial": initial_value.kind,
                "expected": expected_output.kind,
            }
        )

    initial_dtype = _runtime_compatible_dtype(initial_value.dtype)
    expected_dtype = _runtime_compatible_dtype(expected_output.dtype)
    if (
        initial_dtype is not None
        and expected_dtype is not None
        and initial_dtype != expected_dtype
    ):
        mismatches.append(
            {
                "field": "dtype",
                "initial": initial_value.dtype,
                "expected": expected_output.dtype,
            }
        )

    initial_shape = initial_value.shape or _infer_shape(initial_value.values)
    expected_shape = expected_output.shape or _infer_shape(expected_output.values)
    if initial_shape and expected_shape and initial_shape != expected_shape:
        mismatches.append(
            {
                "field": "shape",
                "initial": list(initial_shape),
                "expected": list(expected_shape),
            }
        )

    initial_layout = _runtime_scalar_layout_signature(initial_value.metadata)
    expected_layout = _runtime_scalar_layout_signature(expected_output.metadata)
    binding_layout = _runtime_scalar_layout_signature(binding.metadata)
    if initial_layout and expected_layout and initial_layout != expected_layout:
        mismatches.append(
            {
                "field": "scalarLayout",
                "initial": initial_layout,
                "expected": expected_layout,
            }
        )
    for role, layout in (
        ("initial", initial_layout),
        ("expected", expected_layout),
    ):
        if layout and binding_layout and layout != binding_layout:
            mismatches.append(
                {
                    "field": "scalarLayout",
                    "role": role,
                    "value": layout,
                    "binding": binding_layout,
                }
            )
    return mismatches


def _runtime_compatible_dtype(value: str | None) -> str | None:
    normalized = re.sub(r"\s+", "", str(value or "")).lower()
    aliases = {
        "float": "float32",
        "f32": "float32",
        "int": "int32",
        "i32": "int32",
        "uint": "uint32",
        "u32": "uint32",
    }
    return aliases.get(normalized, normalized or None)


def _runtime_scalar_layout_signature(metadata: Mapping[str, Any]) -> dict[str, Any]:
    layout = metadata.get("scalarLayout")
    if not isinstance(layout, Mapping):
        return {}
    fields = (
        "physicalType",
        "elementType",
        "elementSizeBytes",
        "elementStrideBytes",
        "vectorWidth",
        "componentCount",
        "structMembers",
        "blockMembers",
        "payloadEncoding",
        "alignmentBytes",
        "memberOffsetBytes",
        "storageLayout",
        "runtimeSized",
        "blockSizeBytes",
    )
    return {name: layout[name] for name in fields if name in layout}


def _runtime_resource_value(
    binding: RuntimeResourceBinding,
    values_by_name: Mapping[str, tuple[RuntimeValue, str]],
    *,
    symbol: str | None = None,
) -> tuple[RuntimeValue | None, str | None]:
    candidate_names = []
    for value in (binding.value, binding.name, binding.binding_id, symbol):
        if isinstance(value, str) and value not in candidate_names:
            candidate_names.append(value)
    for candidate in candidate_names:
        # A constant's source symbol is exact. Shortening every generated
        # "name_block" to "block" could bind an unrelated kernel parameter.
        names = (candidate,) if symbol else _runtime_resource_lookup_names(candidate)
        for lookup_name in names:
            match = values_by_name.get(lookup_name)
            if match is not None:
                return match
    return None, None


def _runtime_value_aliases(value: RuntimeValue) -> tuple[str, ...]:
    return _runtime_metadata_aliases(value.metadata)


def _runtime_metadata_aliases(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    aliases: list[str] = []
    for alias_key in _RUNTIME_RESOURCE_ALIAS_KEYS:
        value = metadata.get(alias_key)
        if isinstance(value, str):
            alias = value.strip()
            if alias:
                aliases.append(alias)
            continue
        if isinstance(value, Sequence) and not isinstance(
            value, (bytes, bytearray, str)
        ):
            aliases.extend(
                alias.strip()
                for alias in value
                if isinstance(alias, str) and alias.strip()
            )
    return tuple(_dedupe_strings(aliases))


def _runtime_resource_lookup_names(name: str) -> tuple[str, ...]:
    candidates = [name]
    logical_name = _runtime_resource_logical_name(name)
    if logical_name is not None and logical_name not in candidates:
        candidates.append(logical_name)
    return tuple(candidates)


def _runtime_resource_logical_name(name: str) -> str | None:
    candidate = name.strip()
    if not candidate:
        return None
    parts = candidate.split("|")
    if len(parts) >= 4:
        candidate = parts[-2]
    normalized = candidate
    for suffix in _RUNTIME_RESOURCE_LOGICAL_SUFFIXES:
        if normalized.lower().endswith(suffix.lower()):
            normalized = normalized[: -len(suffix)]
            break
    normalized = normalized.rstrip("_")
    if "_" in normalized:
        normalized = next(
            (part for part in reversed(normalized.split("_")) if part),
            normalized,
        )
    if normalized and normalized != name:
        return normalized
    return None


def _runtime_resource_required(binding: RuntimeResourceBinding) -> bool:
    required = binding.metadata.get("required")
    if isinstance(required, bool):
        return required
    status = binding.metadata.get("status")
    if isinstance(status, str) and status.strip().lower() != "bound":
        return False
    if binding.binding is None:
        return False
    return True


def _runtime_resource_binding_name(binding: RuntimeResourceBinding) -> str | None:
    if binding.name is not None:
        return binding.name
    if binding.binding_id is not None:
        return binding.binding_id
    if binding.binding is not None:
        return str(binding.binding)
    return None


def _runtime_bound_constants(
    contract: RuntimeAdapterContract,
    artifact: Mapping[str, Any],
) -> tuple[tuple[RuntimeBoundConstant, ...], list[dict[str, Any]]]:
    bindings: list[RuntimeBoundConstant] = []
    diagnostics: list[dict[str, Any]] = []
    for constant in contract.specialization_constants:
        if constant.value is not None:
            bindings.append(
                RuntimeBoundConstant(
                    constant=constant,
                    value=constant.value,
                    source="value",
                )
            )
            continue
        if constant.default is not None:
            bindings.append(
                RuntimeBoundConstant(
                    constant=constant,
                    value=constant.default,
                    source="default",
                )
            )
            continue
        if constant.required:
            diagnostic = _runtime_execution_diagnostic(
                "error",
                "project.runtime-verification.constant-unbound",
                "Runtime fixture does not provide a value for a required constant.",
                artifact,
                constant=_runtime_constant_name(constant),
            )
            diagnostics.append(diagnostic)
            bindings.append(
                RuntimeBoundConstant(
                    constant=constant,
                    status="missing",
                    diagnostics=(diagnostic,),
                )
            )
            continue
        bindings.append(
            RuntimeBoundConstant(
                constant=constant,
                source="optional",
                status="unbound",
            )
        )
    return tuple(bindings), diagnostics


def _runtime_constant_name(constant: RuntimeSpecializationConstant) -> Any:
    return constant.name if constant.name is not None else constant.constant_id


def _complete_runtime_dispatch_geometry(
    contract: RuntimeAdapterContract,
) -> RuntimeDispatchGeometry | None:
    dispatch = contract.dispatch
    entry_point = _runtime_dispatch_entry_point(contract, dispatch)
    if dispatch is None:
        if entry_point is None:
            return None
        dispatch = RuntimeDispatchGeometry(
            entry_point=entry_point.name,
            workgroup_size=entry_point.workgroup_size,
        )
    workgroup_size = dispatch.workgroup_size
    if not workgroup_size and entry_point is not None:
        workgroup_size = entry_point.workgroup_size
    global_size = (
        dispatch.global_size or dispatch.grid_size or dispatch.thread_grid_size
    )
    workgroup_count = dispatch.workgroup_count
    if not workgroup_count and global_size and workgroup_size:
        workgroup_count = _runtime_workgroup_count(global_size, workgroup_size)
    if not global_size and workgroup_count and workgroup_size:
        global_size = _runtime_global_size(workgroup_count, workgroup_size)
    return RuntimeDispatchGeometry(
        entry_point=dispatch.entry_point or (entry_point.name if entry_point else None),
        workgroup_size=workgroup_size,
        workgroup_count=workgroup_count,
        global_size=global_size,
        grid_size=dispatch.grid_size,
        thread_grid_size=dispatch.thread_grid_size,
        metadata=dispatch.metadata,
    )


def _runtime_dispatch_entry_point(
    contract: RuntimeAdapterContract, dispatch: RuntimeDispatchGeometry | None
) -> RuntimeEntryPoint | None:
    if not contract.entry_points:
        return None
    if dispatch is not None and dispatch.entry_point is not None:
        for entry_point in contract.entry_points:
            if entry_point.name == dispatch.entry_point:
                return entry_point
    return contract.entry_points[0]


def _runtime_workgroup_count(
    global_size: Sequence[Any], workgroup_size: Sequence[Any]
) -> tuple[int, ...]:
    counts: list[int] = []
    for global_item, workgroup_item in zip(global_size, workgroup_size):
        if not _is_positive_int_like(global_item) or not _is_positive_int_like(
            workgroup_item
        ):
            return ()
        counts.append(math.ceil(int(global_item) / int(workgroup_item)))
    return tuple(counts)


def _runtime_global_size(
    workgroup_count: Sequence[Any], workgroup_size: Sequence[Any]
) -> tuple[int, ...]:
    sizes: list[int] = []
    for count_item, workgroup_item in zip(workgroup_count, workgroup_size):
        if not _is_positive_int_like(count_item) or not _is_positive_int_like(
            workgroup_item
        ):
            return ()
        sizes.append(int(count_item) * int(workgroup_item))
    return tuple(sizes)


def _is_positive_int_like(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _runtime_value_reference(value: RuntimeValue) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": value.name, "kind": value.kind}
    if value.dtype is not None:
        payload["dtype"] = value.dtype
    if value.encoding is not None:
        payload["encoding"] = value.encoding
    shape = value.shape or _infer_shape(value.values)
    if shape:
        payload["shape"] = list(shape)
    if value.metadata:
        payload["metadata"] = dict(value.metadata)
    return payload


def _runtime_diagnostics_have_errors(
    diagnostics: Sequence[Mapping[str, Any]],
) -> bool:
    return any(diagnostic.get("severity") == "error" for diagnostic in diagnostics)


def _runtime_comparison_diagnostics(
    comparisons: Sequence[Mapping[str, Any]], artifact: Mapping[str, Any]
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for comparison in comparisons:
        if comparison.get("status") == PASSED:
            continue
        diagnostics.append(
            _runtime_execution_diagnostic(
                "error",
                "project.runtime-verification.output-mismatch",
                str(comparison.get("message") or "Runtime output comparison failed."),
                artifact,
                output=comparison.get("name"),
                comparison={
                    key: comparison[key]
                    for key in (
                        "name",
                        "kind",
                        "mismatchCount",
                        "maxAbsoluteError",
                        "maxRelativeError",
                    )
                    if key in comparison
                },
            )
        )
    return diagnostics


def _runtime_execution_diagnostic(
    severity: str,
    code: str,
    message: str,
    artifact: Mapping[str, Any],
    **context: Any,
) -> dict[str, Any]:
    return _diagnostic(
        severity,
        code,
        message,
        artifact=_artifact_result_payload(artifact),
        **_runtime_artifact_span_context(artifact),
        **context,
    )


def _runtime_artifact_span_context(artifact: Mapping[str, Any]) -> dict[str, Any]:
    context: dict[str, Any] = {}
    source_span = artifact.get("sourceSpan")
    generated_span = artifact.get("generatedSpan")
    source_map = artifact.get("sourceMap")
    if isinstance(source_map, Mapping):
        source_span = source_span or source_map.get("source")
        generated_span = generated_span or source_map.get("generated")
    if isinstance(source_span, Mapping):
        context["sourceSpan"] = dict(source_span)
        context["location"] = dict(source_span)
    if isinstance(generated_span, Mapping):
        context["generatedSpan"] = dict(generated_span)
    return context


def _executor_availability(
    executor: Any, request: RuntimeExecutionRequest
) -> RuntimeExecutorAvailability:
    probe = getattr(executor, "is_available", None)
    if probe is None:
        return RuntimeExecutorAvailability(True)
    value = probe(request)
    if isinstance(value, RuntimeExecutorAvailability):
        return value
    if isinstance(value, bool):
        return RuntimeExecutorAvailability(value)
    if isinstance(value, Mapping):
        return RuntimeExecutorAvailability(
            bool(value.get("available")),
            reason=(
                value.get("reason") if isinstance(value.get("reason"), str) else None
            ),
            details={
                key: item
                for key, item in value.items()
                if key not in {"available", "reason"}
            },
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = list(value)
        if values:
            reason = (
                values[1] if len(values) > 1 and isinstance(values[1], str) else None
            )
            return RuntimeExecutorAvailability(bool(values[0]), reason=reason)
    raise RuntimeVerificationError("Executor availability probe returned invalid data.")


def _runtime_executor_status_diagnostics(
    status: str, *, target: str, execution: RuntimeExecutorResult
) -> list[dict[str, Any]]:
    if not execution.message and not execution.details:
        return []
    code = (
        "project.runtime-verification.fixture-skipped"
        if status == SKIPPED
        else "project.runtime-verification.executor-unavailable"
    )
    message = execution.message or (
        "Runtime fixture was skipped."
        if status == SKIPPED
        else "Runtime executor is unavailable."
    )
    return [
        _diagnostic(
            "note",
            code,
            message,
            target=target,
            executorStatus=status,
            executorDetails=dict(execution.details) if execution.details else None,
        )
    ]


def _normalize_executor_result(value: Any) -> RuntimeExecutorResult:
    if isinstance(value, RuntimeExecutorResult):
        return value
    if isinstance(value, Mapping):
        return RuntimeExecutorResult(
            status=str(value.get("status", "ok")),
            outputs=value.get("outputs", {}),
            message=(
                value.get("message") if isinstance(value.get("message"), str) else None
            ),
            details=(
                dict(value.get("details"))
                if isinstance(value.get("details"), Mapping)
                else {}
            ),
        )
    return RuntimeExecutorResult(outputs=value)


def _runtime_values_by_name(outputs: Any) -> dict[str, RuntimeValue]:
    if outputs is None:
        return {}
    if isinstance(outputs, RuntimeValue):
        return {outputs.name: outputs}
    if isinstance(outputs, Mapping):
        if "name" in outputs and "values" in outputs:
            value = _parse_runtime_value(outputs, field_name="actualOutputs")
            return {value.name: value}
        result: dict[str, RuntimeValue] = {}
        for name, value in outputs.items():
            if isinstance(value, RuntimeValue):
                result[value.name] = value
                continue
            if isinstance(value, Mapping):
                payload = dict(value)
                payload.setdefault("name", str(name))
                parsed = _parse_runtime_value(
                    payload, field_name=f"actualOutputs.{name}"
                )
            else:
                parsed = RuntimeValue(name=str(name), values=value)
            result[parsed.name] = parsed
        return result
    if isinstance(outputs, Sequence) and not isinstance(
        outputs, (str, bytes, bytearray)
    ):
        result = {}
        for index, output in enumerate(outputs):
            value = (
                output
                if isinstance(output, RuntimeValue)
                else _parse_runtime_value(output, field_name=f"actualOutputs[{index}]")
            )
            result[value.name] = value
        return result
    raise RuntimeVerificationError("Executor outputs must be a mapping or list.")


def _compare_runtime_value(
    expected: RuntimeValue,
    actual: RuntimeValue | None,
    *,
    default_tolerance: RuntimeTolerance,
) -> dict[str, Any]:
    bitwise = expected.encoding is not None
    tolerance = (
        RuntimeTolerance() if bitwise else (expected.tolerance or default_tolerance)
    )
    comparison = {
        "name": expected.name,
        "kind": expected.kind,
        "status": PASSED,
        "tolerance": tolerance.to_json(),
        "expected": _value_metadata(expected),
        "actual": _value_metadata(actual) if actual is not None else None,
        "mismatchCount": 0,
        "maxAbsoluteError": 0.0,
        "maxRelativeError": 0.0,
    }
    if actual is None:
        comparison.update(
            {
                "status": COMPARISON_FAILED,
                "message": "Expected output was not produced.",
                "mismatchCount": 1,
            }
        )
        return comparison
    if bitwise or actual.encoding is not None:
        comparison["comparison"] = "bitwise"
        try:
            validate_value_encoding(expected.encoding, expected.dtype, expected.values)
            validate_value_encoding(actual.encoding, actual.dtype, actual.values)
            if expected.encoding != actual.encoding:
                raise ValueError("Output storage encoding mismatch.")
        except ValueError as exc:
            comparison.update(
                status=COMPARISON_FAILED, message=str(exc), mismatchCount=1
            )
            return comparison
    if (
        expected.dtype is not None
        and actual.dtype is not None
        and expected.dtype != actual.dtype
    ):
        comparison.update(
            {
                "status": COMPARISON_FAILED,
                "message": "Output dtype mismatch.",
                "mismatchCount": 1,
            }
        )
        return comparison

    expected_shape = expected.shape or _infer_shape(expected.values)
    actual_shape = actual.shape or _infer_shape(actual.values)
    if expected_shape and actual_shape and expected_shape != actual_shape:
        comparison.update(
            {
                "status": COMPARISON_FAILED,
                "message": "Output shape mismatch.",
                "expected": {**comparison["expected"], "shape": list(expected_shape)},
                "actual": {**comparison["actual"], "shape": list(actual_shape)},
                "mismatchCount": 1,
            }
        )
        return comparison

    expected_flat = _flatten_values(expected.values)
    actual_flat = _flatten_values(actual.values)
    if len(expected_flat) != len(actual_flat):
        comparison.update(
            {
                "status": COMPARISON_FAILED,
                "message": "Output value count mismatch.",
                "mismatchCount": abs(len(expected_flat) - len(actual_flat)) or 1,
            }
        )
        return comparison

    allow_nonfinite_tokens = (
        not bitwise
        and expected.dtype in {None, "float32"}
        and actual.dtype in {None, "float32"}
    )
    non_finite_seen = False
    mismatch_count = 0
    first_mismatch = None
    max_absolute = 0.0
    max_relative = 0.0
    for index, (expected_item, actual_item) in enumerate(
        zip(expected_flat, actual_flat)
    ):
        if not bitwise:
            expected_num = _numeric_float(
                expected_item, allow_nonfinite_tokens=allow_nonfinite_tokens
            )
            actual_num = _numeric_float(
                actual_item, allow_nonfinite_tokens=allow_nonfinite_tokens
            )
            if (expected_num is not None and not math.isfinite(expected_num)) or (
                actual_num is not None and not math.isfinite(actual_num)
            ):
                non_finite_seen = True
        matches, absolute_error, relative_error = (
            (
                expected_item == actual_item,
                0.0 if expected_item == actual_item else 1.0,
                0.0,
            )
            if bitwise
            else _values_match(
                expected_item,
                actual_item,
                tolerance,
                allow_nonfinite_tokens=allow_nonfinite_tokens,
            )
        )
        max_absolute = max(max_absolute, absolute_error)
        if not math.isinf(relative_error):
            max_relative = max(max_relative, relative_error)
        elif not math.isinf(max_relative):
            max_relative = math.inf
        if not matches:
            mismatch_count += 1
            if first_mismatch is None:
                first_mismatch = {
                    "index": index,
                    "expected": _json_scalar(expected_item),
                    "actual": _json_scalar(actual_item),
                    "absoluteError": _json_metric(absolute_error),
                    "relativeError": _json_metric(relative_error),
                }
    if non_finite_seen:
        comparison["nonFinitePolicy"] = "signed-infinity-and-nan-class"
    comparison["mismatchCount"] = mismatch_count
    comparison["maxAbsoluteError"] = _json_metric(max_absolute)
    comparison["maxRelativeError"] = _json_metric(max_relative)
    if mismatch_count:
        comparison["status"] = COMPARISON_FAILED
        comparison["message"] = (
            "Output storage bits differ."
            if bitwise
            else "Output values differ beyond tolerance."
        )
        comparison["firstMismatch"] = first_mismatch
    return comparison


def _value_metadata(value: RuntimeValue | None) -> dict[str, Any]:
    if value is None:
        return {}
    payload: dict[str, Any] = {}
    if value.dtype is not None:
        payload["dtype"] = value.dtype
    if value.encoding is not None:
        payload["encoding"] = value.encoding
    shape = value.shape or _infer_shape(value.values)
    if shape:
        payload["shape"] = list(shape)
    return payload


def _infer_shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        length = len(value)
        if length == 0:
            return (0,)
        child_shapes = [_infer_shape(item) for item in value]
        first = child_shapes[0]
        if all(shape == first for shape in child_shapes):
            return (length,) + first
        return (length,)
    return ()


def _flatten_values(value: Any) -> list[Any]:
    return flatten_values(value, keep_none=True)


def _values_match(
    expected: Any,
    actual: Any,
    tolerance: RuntimeTolerance,
    *,
    allow_nonfinite_tokens: bool = False,
) -> tuple[bool, float, float]:
    if isinstance(expected, bool) or isinstance(actual, bool):
        matches = type(expected) is bool and type(actual) is bool and expected == actual
        return matches, 0.0 if matches else 1.0, 0.0
    expected_number = _numeric_float(
        expected, allow_nonfinite_tokens=allow_nonfinite_tokens
    )
    actual_number = _numeric_float(
        actual, allow_nonfinite_tokens=allow_nonfinite_tokens
    )
    if expected_number is not None and actual_number is not None:
        if math.isnan(expected_number) or math.isnan(actual_number):
            matches = math.isnan(expected_number) and math.isnan(actual_number)
            return matches, 0.0 if matches else math.inf, 0.0 if matches else math.inf
        if math.isinf(expected_number) or math.isinf(actual_number):
            matches = expected_number == actual_number
            return matches, 0.0 if matches else math.inf, 0.0 if matches else math.inf
        absolute_error = abs(actual_number - expected_number)
        relative_error = (
            absolute_error / abs(expected_number)
            if expected_number != 0
            else (0.0 if absolute_error == 0 else math.inf)
        )
        allowed = tolerance.absolute + tolerance.relative * abs(expected_number)
        return absolute_error <= allowed, absolute_error, relative_error
    return expected == actual, 0.0 if expected == actual else 1.0, 0.0


def _numeric_float(value: Any, *, allow_nonfinite_tokens: bool = False) -> float | None:
    if _is_number(value):
        return float(value)
    if allow_nonfinite_tokens and isinstance(value, str):
        return NONFINITE_FLOAT_TOKENS.get(value)
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_scalar(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "+infinity" if value > 0 else "-infinity"
    return value


def _json_metric(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _runtime_verification_summary(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    statuses = Counter(result.get("status") for result in results)
    runtime_failed = statuses[RUNTIME_FAILED]
    translation_failed = statuses[TRANSLATION_FAILED]
    comparison_failed = statuses[COMPARISON_FAILED]
    return {
        "fixtureCount": len(results),
        "passedCount": statuses[PASSED],
        "skippedCount": statuses[SKIPPED],
        "unavailableCount": statuses[UNAVAILABLE],
        "translationFailedCount": translation_failed,
        "runtimeFailedCount": runtime_failed,
        "comparisonFailedCount": comparison_failed,
        "failedCount": runtime_failed + translation_failed + comparison_failed,
    }


def _fixture_result(
    fixture: RuntimeFixture,
    *,
    status: str,
    failure_phase: str | None = None,
    artifact: Mapping[str, Any] | None = None,
    adapter_contract: RuntimeAdapterContract | None = None,
    runtime_execution: RuntimeExecutionPlan | None = None,
    executor: Mapping[str, Any] | None = None,
    comparisons: Sequence[Mapping[str, Any]] = (),
    diagnostics: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    result = {
        "fixture": fixture.id,
        "selector": fixture.selector.to_json(),
        "status": status,
        "artifact": _artifact_result_payload(artifact),
        "executor": dict(executor) if isinstance(executor, Mapping) else None,
        "comparisons": [dict(comparison) for comparison in comparisons],
        "diagnostics": [dict(diagnostic) for diagnostic in diagnostics],
    }
    if fixture.entry_point is not None:
        result["entryPoint"] = fixture.entry_point
    if adapter_contract is not None:
        adapter_payload = adapter_contract.to_json()
        if adapter_payload:
            result["runtimeAdapter"] = adapter_payload
    if runtime_execution is not None:
        result["runtimeExecution"] = runtime_execution.to_json()
    if failure_phase is not None:
        result["failurePhase"] = failure_phase
    return result


def _artifact_result_payload(
    artifact: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if artifact is None:
        return None
    payload = {}
    for field_name in (
        "id",
        "source",
        "path",
        "packagePath",
        "target",
        "sourceBackend",
        "stage",
        "variant",
        "variantKey",
        "status",
        "error",
        "toolchain",
        "toolchainRuns",
        "runtimeDataStatus",
    ):
        if field_name in artifact:
            payload[field_name] = artifact[field_name]
    return payload


def _diagnostic(
    severity: str, code: str, message: str, **context: Any
) -> dict[str, Any]:
    diagnostic = {"severity": severity, "code": code, "message": message}
    for key, value in context.items():
        if value is not None:
            diagnostic[key] = value
    return diagnostic
