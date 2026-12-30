"""Host-interface reflection helpers for packaged runtime artifacts."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from crosstl.integral_literals import (
    CFamilyIntegralLiteralError,
    parse_c_family_integral_literal,
)
from crosstl.project.buffer_requirements import (
    MAX_BINDING_SIZE,
    source_buffer_minimum_elements,
)
from crosstl.project.entry_ownership import (
    source_users,
    spirv_users,
    with_entry_points,
)
from crosstl.project.hlsl_record_layout import hlsl_record_layout
from crosstl.project.storage_record_layout import (
    MAX_STORAGE_RECORD_ARRAY_LENGTH,
    storage_record_layout,
)
from crosstl.project.uniform_layout import (
    hlsl_constant_buffer_block_layout,
    std140_block_layout,
)
from crosstl.project.workgroup_size_reflection import (
    WorkgroupSizeReflectionError,
    glsl_execution_config,
    hlsl_host_chosen_execution_config,
    spirv_entry_execution_config,
    spirv_workgroup_size_builtin,
)
from crosstl.translator.buffer_sizes import (
    apply_buffer_sizes,
    parse_buffer_size_header,
)
from crosstl.translator.codegen.glsl_vulkan_descriptor_sets import (
    DESCRIPTOR_BINDING_MACRO,
)
from crosstl.translator.codegen.hlsl_specialization_macros import (
    HLSL_SPECIALIZATION_MACRO_RE,
)
from crosstl.translator.codegen.stage_utils import compute_local_size
from crosstl.translator.dispatch_region_contract import parse_dispatch_region_header
from crosstl.translator.frozen_specializations import parse_frozen_specializations
from crosstl.translator.function_table_records import parse_function_table_header
from crosstl.translator.immutable_storage import (
    apply_immutable_storage,
    parse_immutable_storage_header,
)
from crosstl.translator.metadata_preconditions import (
    apply_metadata_preconditions,
    parse_metadata_precondition_header,
)
from crosstl.translator.resource_identity import (
    apply_resource_identities,
    parse_resource_identities,
)
from crosstl.translator.resource_storage import (
    RESOURCE_STORAGE_PREFIX,
    apply_resource_storage,
    parse_resource_storage_header,
)

REFLECTION_DIAGNOSTIC_PREFIX = "project.runtime-package-inspection"
REFLECTION_TOOL_UNAVAILABLE = (
    f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-reflection-tool-unavailable"
)
REFLECTION_UNSUPPORTED_FORMAT = (
    f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-reflection-unsupported-format"
)
REFLECTION_AMBIGUOUS_BINDING = (
    f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-reflection-ambiguous-binding"
)
REFLECTION_INCOMPLETE_OUTPUT = (
    f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-reflection-incomplete-output"
)
REFLECTION_EMPTY = f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-empty"
REFLECTION_PARSE_FAILED = (
    f"{REFLECTION_DIAGNOSTIC_PREFIX}.host-interface-reflection-parse-failed"
)
REFLECTION_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class ReflectionDiagnostic:
    """Structured reflection diagnostic carried alongside stable code strings."""

    code: str
    message: str
    severity: str = "warning"
    category: str = "reflection"
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
        }
        if self.details:
            payload["details"] = dict(self.details)
        return payload


def host_interface_record(
    *,
    status: str,
    source: str,
    parser: str | None,
    artifact_format: str | None = None,
    entry_points: Sequence[Mapping[str, Any]] = (),
    resources: Sequence[Mapping[str, Any]] = (),
    constants: Sequence[Mapping[str, Any]] = (),
    specialization_constants: Sequence[Mapping[str, Any]] = (),
    diagnostics: Sequence[str | Mapping[str, Any] | ReflectionDiagnostic] = (),
) -> dict[str, Any]:
    scalar_constants = []
    reflected_specializations = [dict(item) for item in specialization_constants]
    for constant in constants:
        payload = dict(constant)
        if str(payload.get("kind", "")).lower() in {
            "function-constant",
            "specialization-constant",
        }:
            reflected_specializations.append(payload)
        else:
            scalar_constants.append(payload)
    deduplicated_specializations = []
    seen_specializations = set()
    for constant in reflected_specializations:
        key = (
            constant.get("id"),
            constant.get("name"),
            constant.get("kind"),
        )
        if key in seen_specializations:
            continue
        seen_specializations.add(key)
        deduplicated_specializations.append(constant)
    diagnostic_records = [
        _diagnostic_record(diagnostic).to_json() for diagnostic in diagnostics
    ]
    return {
        "status": status,
        "source": source,
        "parser": parser,
        "artifactFormat": artifact_format,
        "entryPointCount": len(entry_points),
        "resourceCount": len(resources),
        "constantCount": len(scalar_constants),
        "specializationConstantCount": len(deduplicated_specializations),
        "entryPoints": [dict(entry_point) for entry_point in entry_points],
        "resources": [dict(resource) for resource in resources],
        "constants": scalar_constants,
        "specializationConstants": deduplicated_specializations,
        "diagnostics": [record["code"] for record in diagnostic_records],
        "diagnosticRecords": diagnostic_records,
    }


def empty_host_interface_record(
    status: str,
    *,
    parser: str | None = None,
    source: str = "package-artifact",
    artifact_format: str | None = None,
    diagnostics: Sequence[str | Mapping[str, Any] | ReflectionDiagnostic] = (),
) -> dict[str, Any]:
    return host_interface_record(
        status=status,
        source=source,
        parser=parser,
        artifact_format=artifact_format,
        diagnostics=diagnostics,
    )


def reflect_target_host_interface(
    artifact_path: Path,
    *,
    target: str,
    artifact_format: str | None = None,
    stage: str | None = None,
    tool_resolver: Callable[[str], str | None] | None = None,
) -> dict[str, Any] | None:
    """Reflect supported target artifacts into the common hostInterface record."""

    normalized_target = target.strip().lower()
    resolver = tool_resolver or shutil.which
    suffix = artifact_path.suffix.lower()
    try:
        if normalized_target in {"directx", "hlsl", "dxil"}:
            if suffix in {".dxil", ".cso"}:
                return empty_host_interface_record(
                    "unsupported",
                    parser="directx-reflection",
                    source="compiled-artifact",
                    artifact_format=artifact_format or "DXIL bytecode",
                    diagnostics=(
                        ReflectionDiagnostic(
                            REFLECTION_UNSUPPORTED_FORMAT,
                            "DirectX bytecode reflection is not available in this "
                            "bounded reflector; provide HLSL source or external "
                            "reflection metadata.",
                            details={"target": normalized_target, "suffix": suffix},
                        ),
                    ),
                )
            return _reflect_resource_identities(
                artifact_path,
                _reflect_hlsl_source(
                    artifact_path,
                    artifact_format=artifact_format or "HLSL source",
                    stage=stage,
                ),
            )
        if normalized_target in {"opengl", "glsl", "webgl"}:
            return _reflect_resource_identities(
                artifact_path,
                _reflect_glsl_source(
                    artifact_path,
                    parser=(
                        "webgl-reflection"
                        if normalized_target == "webgl"
                        else "opengl-reflection"
                    ),
                    artifact_format=artifact_format or "GLSL source",
                    stage=stage,
                ),
            )
        if normalized_target in {"metal", "msl"}:
            return _reflect_resource_identities(
                artifact_path,
                _reflect_metal_source(
                    artifact_path,
                    artifact_format=artifact_format or "Metal source",
                    stage=stage,
                ),
            )
        if normalized_target in {"vulkan", "spirv", "spv"}:
            return _reflect_spirv_artifact(
                artifact_path,
                artifact_format=artifact_format,
                tool_resolver=resolver,
            )
    except OSError as exc:
        return empty_host_interface_record(
            "failed",
            parser=f"{normalized_target}-reflection",
            source="compiled-artifact",
            artifact_format=artifact_format,
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Runtime artifact reflection failed: {exc}",
                    severity="error",
                    details={"target": normalized_target, "path": str(artifact_path)},
                ),
            ),
        )
    return None


def _with_function_tables(source, record):
    """Add the record of the program's tables of functions, if ``source`` has one, to the interface ``record``."""
    try:
        tables = parse_function_table_header(source)
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Function table reflection failed: {exc}",
                    severity="error",
                    details={"contract": "function-tables"},
                ),
            ),
        )
    if tables:
        record["functionTables"] = tables
    return record


def _reflect_resource_identities(artifact_path, record):
    if record["status"] == "failed":
        return record
    source = artifact_path.read_text(encoding="utf-8")
    if (
        record["parser"] != "directx-reflection"
        and RESOURCE_STORAGE_PREFIX.rstrip() in source
    ):
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    "Encoded resource storage contracts require DirectX reflection.",
                    severity="error",
                    details={"contract": "resource-storage"},
                ),
            ),
        )
    try:
        identities = parse_resource_identities(source)
        apply_resource_identities(
            record["resources"], identities, record["entryPoints"]
        )
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Resource identity reflection failed: {exc}",
                    severity="error",
                    details={"contract": "source-resource-identity"},
                ),
            ),
        )
    try:
        frozen = parse_frozen_specializations(source)
        live = record["specializationConstants"]
        if any(
            item["id"] == other.get("id") or item["name"] == other.get("name")
            for item in frozen
            for other in live
        ):
            raise ValueError("A frozen specialization remains runtime-specializable.")
        if frozen:
            names = [entry["name"] for entry in record["entryPoints"]]
            frozen = with_entry_points(
                frozen, source_users(_strip_comments(source), names)
            )
        record["specializationConstants"] = [*live, *frozen]
        record["specializationConstantCount"] = len(live) + len(frozen)
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Frozen specialization reflection failed: {exc}",
                    severity="error",
                    details={"contract": "frozen-specialization"},
                ),
            ),
        )
    try:
        conditions = parse_metadata_precondition_header(source)
        apply_metadata_preconditions(record["resources"], conditions)
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Metadata precondition reflection failed: {exc}",
                    severity="error",
                    details={"contract": "metadata-precondition"},
                ),
            ),
        )
    try:
        apply_immutable_storage(
            record["resources"], parse_immutable_storage_header(source)
        )
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Immutable storage reflection failed: {exc}",
                    severity="error",
                    details={"contract": "immutable-storage"},
                ),
            ),
        )
    try:
        apply_buffer_sizes(record["resources"], parse_buffer_size_header(source))
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Buffer size reflection failed: {exc}",
                    severity="error",
                    details={"contract": "buffer-sizes"},
                ),
            ),
        )
    record = _with_function_tables(source, record)
    if record["status"] == "failed":
        return record
    try:
        region = parse_dispatch_region_header(source)
        if region is not None:
            entries = record["entryPoints"]
            if (
                record["parser"] not in {"directx-reflection", "opengl-reflection"}
                or len(entries) != 1
                or entries[0].get("stage") != "compute"
                or compute_local_size(entries[0].get("executionConfig"))
                != tuple(str(n) for n in region.workgroup_size)
            ):
                raise ValueError(
                    "Dispatch region differs from the reflected compute entry."
                )
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser=record["parser"],
            artifact_format=record["artifactFormat"],
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    f"Dispatch region reflection failed: {exc}",
                    severity="error",
                    details={"contract": "dispatch-region"},
                ),
            ),
        )
    return record


def _diagnostic_record(
    diagnostic: str | Mapping[str, Any] | ReflectionDiagnostic,
) -> ReflectionDiagnostic:
    if isinstance(diagnostic, ReflectionDiagnostic):
        return diagnostic
    if isinstance(diagnostic, Mapping):
        code = diagnostic.get("code")
        return ReflectionDiagnostic(
            str(code) if code else REFLECTION_INCOMPLETE_OUTPUT,
            str(diagnostic.get("message") or code or "Reflection diagnostic."),
            severity=str(diagnostic.get("severity") or "warning"),
            category=str(diagnostic.get("category") or "reflection"),
            details=(
                dict(diagnostic.get("details"))
                if isinstance(diagnostic.get("details"), Mapping)
                else {}
            ),
        )
    return ReflectionDiagnostic(str(diagnostic), str(diagnostic))


def _status_for_reflection(
    entry_points: Sequence[Mapping[str, Any]],
    resources: Sequence[Mapping[str, Any]],
    constants: Sequence[Mapping[str, Any]],
    specialization_constants: Sequence[Mapping[str, Any]],
    diagnostics: Sequence[ReflectionDiagnostic],
) -> str:
    codes = {diagnostic.code for diagnostic in diagnostics}
    if REFLECTION_PARSE_FAILED in codes:
        return "failed"
    if REFLECTION_UNSUPPORTED_FORMAT in codes:
        return "unsupported"
    if REFLECTION_TOOL_UNAVAILABLE in codes:
        return "unavailable"
    if REFLECTION_AMBIGUOUS_BINDING in codes:
        return "ambiguous"
    if REFLECTION_INCOMPLETE_OUTPUT in codes:
        return "incomplete"
    if (
        not entry_points
        and not resources
        and not constants
        and not specialization_constants
    ):
        return "unavailable"
    return "ready"


def _finalize_reflection(
    *,
    parser: str,
    artifact_format: str,
    entry_points: Sequence[Mapping[str, Any]],
    resources: Sequence[Mapping[str, Any]],
    constants: Sequence[Mapping[str, Any]],
    specialization_constants: Sequence[Mapping[str, Any]] = (),
    diagnostics: Sequence[ReflectionDiagnostic] = (),
    users: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """The reflection of an artifact, in which ``users`` has the names that each entry point reaches."""
    resources = with_entry_points(resources, users)
    constants = with_entry_points(constants, users)
    specialization_constants = with_entry_points(specialization_constants, users)
    current_diagnostics = list(diagnostics)
    if (
        not entry_points
        and not resources
        and not constants
        and not specialization_constants
    ):
        current_diagnostics.append(
            ReflectionDiagnostic(
                REFLECTION_EMPTY,
                "No entry points, resources, constants, or specialization "
                "constants were reflected.",
                severity="warning",
            )
        )
    current_diagnostics.extend(_binding_diagnostics(resources, parser=parser))
    return host_interface_record(
        status=_status_for_reflection(
            entry_points,
            resources,
            constants,
            specialization_constants,
            current_diagnostics,
        ),
        source="compiled-artifact",
        parser=parser,
        artifact_format=artifact_format,
        entry_points=entry_points,
        resources=resources,
        constants=constants,
        specialization_constants=specialization_constants,
        diagnostics=current_diagnostics,
    )


def _binding_diagnostics(
    resources: Sequence[Mapping[str, Any]],
    *,
    parser: str,
) -> list[ReflectionDiagnostic]:
    diagnostics = []
    seen: dict[tuple[Any, Any, Any], tuple[str, tuple[str, ...]]] = {}
    for resource in resources:
        resource_name = str(resource.get("name") or "<unnamed>")
        binding = resource.get("binding")
        set_number = resource.get("set")
        if binding is None:
            diagnostics.append(
                ReflectionDiagnostic(
                    REFLECTION_INCOMPLETE_OUTPUT,
                    f"Reflected resource {resource_name} is missing a binding.",
                    details={"resource": resource_name},
                )
            )
            continue
        binding_namespace = _reflection_binding_namespace(resource, parser=parser)
        coordinate = (
            binding_namespace,
            0 if set_number is None else set_number,
            binding,
        )
        owners = _resource_entry_points(resource)
        if coordinate in seen:
            conflicting_resource, conflicting_owners = seen[coordinate]
            if (
                owners
                and conflicting_owners
                and set(owners).isdisjoint(conflicting_owners)
            ):
                continue
            details = {
                "resource": resource_name,
                "conflictingResource": conflicting_resource,
                "set": coordinate[1],
                "binding": coordinate[2],
            }
            if binding_namespace is not None:
                details["bindingNamespace"] = binding_namespace
            diagnostics.append(
                ReflectionDiagnostic(
                    REFLECTION_AMBIGUOUS_BINDING,
                    "Multiple reflected resources use the same binding coordinate.",
                    details=details,
                )
            )
        else:
            seen[coordinate] = (resource_name, owners)
    return diagnostics


def _reflection_binding_namespace(
    resource: Mapping[str, Any],
    *,
    parser: str,
) -> str | None:
    if parser == "metal-reflection":
        kind = str(resource.get("kind") or "").lower()
        if kind == "texture":
            return "texture"
        if kind == "sampler":
            return "sampler"
        return "buffer"
    if parser != "directx-reflection":
        return None
    kind = str(resource.get("kind") or "").lower()
    type_name = str(resource.get("type") or "").lower()
    access = str(resource.get("access") or "").lower()
    if kind == "constant-buffer" or type_name.startswith("constantbuffer"):
        return "cbv"
    if kind == "sampler" or "sampler" in type_name:
        return "sampler"
    if access == "read_write" or type_name.startswith("rw"):
        return "uav"
    return "srv"


def _resource_entry_points(resource: Mapping[str, Any]) -> tuple[str, ...]:
    metadata = resource.get("metadata")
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
    return tuple(dict.fromkeys(names))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _strip_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//.*", "", source)


def _int_value(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return parse_c_family_integral_literal(value)
    except CFamilyIntegralLiteralError:
        return None


def _parse_register(register_text: str | None) -> tuple[int | None, int | None]:
    if not register_text:
        return None, None
    match = re.search(
        r"\b[btus]\s*(?P<binding>\d+)(?:\s*,\s*space\s*(?P<set>\d+))?",
        register_text,
        re.IGNORECASE,
    )
    if match is None:
        return None, None
    set_number = _int_value(match.group("set"))
    return 0 if set_number is None else set_number, _int_value(match.group("binding"))


# The stage is a keyword or an attribute, and other attributes may stand around it:
# ``[[max_total_threads_per_threadgroup(64)]] kernel void f(``, ``[[mesh, max_total_threads_per_threadgroup(64)]] void f(``.
METAL_ENTRY_HEADER_RE = re.compile(
    r"^[ \t]*(?:\[\[[^\[\]{};]*\]\]\s*)*?"
    r"(?:(?P<stage>kernel|vertex|fragment|mesh|object)\s+"
    r"|\[\[\s*(?P<stage_attribute>kernel|vertex|fragment|mesh|object)\b[^\[\]{};]*\]\]\s*)"
    r"(?:\[\[[^\[\]{};]*\]\]\s*)*"
    r"[^\n{};()]*?\b(?P<name>[A-Za-z_]\w*)\s*\(",
    re.MULTILINE,
)
METAL_RESOURCE_ATTRIBUTE_RE = re.compile(
    r"\[\[\s*(?P<kind>buffer|texture|sampler)\s*\(\s*(?P<binding>\d+)\s*\)\s*\]\]"
)
METAL_FUNCTION_CONSTANT_RE = re.compile(
    r"\bconstant\s+(?P<type>[A-Za-z_]\w*(?:\s*<[^;]+>)?)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"\[\[\s*function_constant\s*\(\s*(?P<id>\d+)\s*\)\s*\]\]\s*;"
)
# A specialization constant that sizes an array cannot be a function constant, so the Metal generator reads it from
# a preprocessor macro named after its id; the host specializes it through MTLCompileOptions.preprocessorMacros.
METAL_SPECIALIZATION_MACRO_RE = re.compile(
    r"^[ \t]*#[ \t]*ifndef[ \t]+(?P<macro>CROSSGL_SPECIALIZATION_CONSTANT_ID_(?P<id>\d+))[ \t]*\n"
    r"[ \t]*#[ \t]*define[ \t]+(?P=macro)[ \t]+(?P<default>[^\n]*?)[ \t]*\n"
    r"[ \t]*#[ \t]*endif[ \t]*\n"
    r"(?:[ \t]*__attribute__\s*\(\(\s*unused\s*\)\)\s*)?[ \t]*constant\s+"
    r"(?P<type>[A-Za-z_]\w*)\s+(?P<name>[A-Za-z_]\w*)\s*=\s*"
    r"(?P=type)\s*\(\s*(?P=macro)\s*\)\s*;",
    re.MULTILINE,
)


def _metal_matching_parenthesis(source: str, start: int) -> int | None:
    depth = 0
    index = start
    while index < len(source):
        character = source[index]
        if character in {'"', "'"}:
            index = _skip_hlsl_quoted_text(source, index)
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index
            if depth < 0:
                return None
        index += 1
    return None


def _split_metal_parameters(parameters: str) -> list[str]:
    parts = []
    start = 0
    depths = {"(": 0, "[": 0, "<": 0, "{": 0}
    closers = {")": "(", "]": "[", ">": "<", "}": "{"}
    index = 0
    while index < len(parameters):
        character = parameters[index]
        if character in {'"', "'"}:
            index = _skip_hlsl_quoted_text(parameters, index)
            continue
        if character in depths:
            depths[character] += 1
        elif character in closers:
            opener = closers[character]
            if depths[opener] > 0:
                depths[opener] -= 1
        elif character == "," and not any(depths.values()):
            part = parameters[start:index].strip()
            if part:
                parts.append(part)
            start = index + 1
        index += 1
    part = parameters[start:].strip()
    if part:
        parts.append(part)
    return parts


def _metal_resource_from_parameter(
    parameter: str,
    *,
    entry_point: str,
) -> dict[str, Any] | None:
    attribute = METAL_RESOURCE_ATTRIBUTE_RE.search(parameter)
    if attribute is None:
        return None
    declaration = parameter[: attribute.start()].strip()
    name_match = re.search(r"(?P<name>[A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)?$", declaration)
    if name_match is None:
        return None
    name = name_match.group("name")
    type_name = " ".join(declaration[: name_match.start()].split())
    if not type_name:
        return None

    attribute_kind = attribute.group("kind")
    if attribute_kind == "texture":
        kind = "texture"
        access_match = re.search(
            r"\baccess\s*::\s*(read|write|read_write)\b", type_name
        )
        access = access_match.group(1) if access_match is not None else "read"
    elif attribute_kind == "sampler":
        kind = "sampler"
        access = "read"
    else:
        kind = "constant-buffer" if re.search(r"\bconstant\b", type_name) else "buffer"
        access = (
            "read"
            if kind == "constant-buffer" or re.search(r"\bconst\b", type_name)
            else "read_write"
        )

    return {
        "name": name,
        "kind": kind,
        "type": type_name,
        "set": 0,
        "binding": _int_value(attribute.group("binding")),
        "access": access,
        "metadata": {"entryPoint": entry_point},
    }


def _reflect_metal_source(
    artifact_path: Path,
    *,
    artifact_format: str,
    stage: str | None,
) -> dict[str, Any]:
    source = _strip_comments(_read_text(artifact_path))
    struct_declarations = _scalar_struct_declarations(source, member_functions=True)
    entry_points = []
    resources = []
    stage_names = {
        "kernel": "compute",
        "vertex": "vertex",
        "fragment": "fragment",
        "mesh": "mesh",
        "object": "task",
    }
    forced_stage = _stage_name(stage)
    for match in METAL_ENTRY_HEADER_RE.finditer(source):
        parameter_start = match.end() - 1
        parameter_end = _metal_matching_parenthesis(source, parameter_start)
        if parameter_end is None:
            continue
        entry_name = match.group("name")
        entry_points.append(
            {
                "name": entry_name,
                "stage": (
                    forced_stage
                    or stage_names[
                        match.group("stage") or match.group("stage_attribute")
                    ]
                ),
                "executionConfig": {},
            }
        )
        for parameter in _split_metal_parameters(
            source[parameter_start + 1 : parameter_end]
        ):
            resource = _metal_resource_from_parameter(
                parameter,
                entry_point=entry_name,
            )
            if resource is not None:
                layout = _metal_buffer_layout(resource, struct_declarations)
                if layout is not None:
                    resource["scalarLayout"] = layout
                resources.append(resource)

    specialization_constants = []
    for match in METAL_FUNCTION_CONSTANT_RE.finditer(source):
        source_type = " ".join(match.group("type").split())
        specialization_constants.append(
            {
                "name": match.group("name"),
                "kind": "function-constant",
                "id": _int_value(match.group("id")),
                "dtype": source_type,
                "sourceType": source_type,
                "required": True,
                "overridden": False,
                "overrideStatus": "not-overridden",
                "status": "required",
                "source": "metal.function_constant",
            }
        )
    for match in METAL_SPECIALIZATION_MACRO_RE.finditer(source):
        default_value = _literal_value(match.group("default"))
        specialization_constants.append(
            {
                "name": match.group("name"),
                "kind": "preprocessor-macro",
                "id": _int_value(match.group("id")),
                "macro": match.group("macro"),
                "dtype": match.group("type"),
                "sourceType": match.group("type"),
                "default": default_value,
                "defaultValue": default_value,
                "required": False,
                "overridden": False,
                "overrideStatus": "not-overridden",
                "status": "defaulted",
                "source": "metal.preprocessor_macro",
            }
        )

    return _finalize_reflection(
        parser="metal-reflection",
        artifact_format=artifact_format,
        entry_points=entry_points,
        resources=resources,
        constants=[],
        specialization_constants=specialization_constants,
        diagnostics=[],
        users=source_users(source, [entry["name"] for entry in entry_points]),
    )


def _metal_buffer_layout(
    resource: Mapping[str, Any],
    struct_declarations: Mapping[str, list[tuple[str, str, int | None]]],
) -> dict[str, Any] | None:
    if resource["kind"] not in {"buffer", "constant-buffer"}:
        return None
    # ``volatile`` and MSL 3.2's ``coherent(device|system)`` change how
    # accesses are ordered and made visible, not the bytes they address.
    match = re.fullmatch(
        r"(?P<qualifiers>(?:(?:const|device|constant|volatile|"
        r"coherent\s*\(\s*(?:device|system)\s*\))\s+)+)"
        r"(?P<type>[A-Za-z_]\w*)\s*(?P<reference>[*&])",
        resource["type"],
    )
    if match is None:
        return None
    qualifiers = [
        re.sub(r"\s+", "", item)
        for item in re.findall(
            r"coherent\s*\(\s*\w+\s*\)|\w+", match.group("qualifiers")
        )
    ]
    coherence = [item for item in qualifiers if item.startswith("coherent")]
    if (
        len(qualifiers) != len(set(qualifiers))
        or len(set(qualifiers) & {"device", "constant"}) != 1
        or len(coherence) > 1
        # Coherence qualifies device memory only.
        or (coherence and "device" not in qualifiers)
    ):
        return None
    pointer = match.group("reference") == "*"
    device_reference = not pointer and "device" in qualifiers
    type_name = match.group("type")
    scalar = re.fullmatch(
        r"(bfloat|half|float|int|uint|short|ushort|int16_t|uint16_t|long|ulong|int64_t|uint64_t|bool|char|uchar|int8_t|uint8_t)([24]?)",
        type_name,
    )
    if scalar is None:
        if pointer:
            return _struct_buffer_layout(
                type_name, struct_declarations, storage_layout="metal-buffer"
            )
        if "constant" not in qualifiers:
            return None
        # ``constant Record&`` reads the first record of its buffer binding,
        # so the binding must hold at least one complete record.
        layout = _struct_buffer_layout(
            type_name, struct_declarations, storage_layout="metal-buffer"
        )
        if layout is None or layout.get("elementType") != "record":
            return None
        layout["minimumBindingSizeBytes"] = layout["elementStrideBytes"]
        return layout
    base, width_text = scalar.groups()
    base = {
        "long": "int64_t",
        "ulong": "uint64_t",
        "int8_t": "char",
        "uint8_t": "uchar",
        "int16_t": "short",
        "uint16_t": "ushort",
    }.get(base, base)
    width = int(width_text or 1)
    if base in {"int64_t", "uint64_t", "bool"} and width != 1:
        return None
    size = (1 if base == "bool" else SCALAR_PHYSICAL_SIZES[base]) * width
    layout = _physical_value_layout(
        base,
        vector_width=width,
        storage_layout=(
            "metal-buffer" if pointer or device_reference else "metal-constant"
        ),
        alignment_bytes=size,
        runtime_sized=pointer,
        block_size_bytes=None if pointer else size,
    )
    if device_reference:
        layout["minimumBindingSizeBytes"] = size
    return layout


HLSL_NUMTHREADS_RE = re.compile(
    r"\[\s*numthreads\s*\(\s*([^,\]]+)\s*,\s*([^,\]]+)\s*,\s*([^,\]]+)\s*\)\s*\]",
    re.IGNORECASE,
)
HLSL_SHADER_ATTR_RE = re.compile(
    r"\[\s*shader\s*\(\s*\"([^\"]+)\"\s*\)\s*\]", re.IGNORECASE
)
HLSL_CBUFFER_RE = re.compile(
    r"\b(?P<kind>c?buffer|tbuffer)\s+(?P<name>[A-Za-z_]\w*)"
    r"(?:\s*:\s*register\s*\((?P<register>[^)]*)\))?\s*\{",
    re.IGNORECASE,
)
HLSL_RESOURCE_RE = re.compile(
    r"\b(?P<type>(?:RW)?(?:StructuredBuffer|ByteAddressBuffer|Buffer|Texture\w+|"
    r"RWTexture\w+|SamplerState|SamplerComparisonState|ConstantBuffer)"
    r"(?:\s*<[^;>{}]+>)?)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:\:\s*register\s*\((?P<register>[^)]*)\))?\s*;",
    re.IGNORECASE,
)
HLSL_CONSTANT_RE = re.compile(
    r"\b(?:static\s+)?const\s+"
    r"(?P<type>bool|int|uint|float|double|half|(?:float|int|uint)16_t|u?int64_t)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>[^;]+);",
    re.IGNORECASE,
)
HLSL_VALUE_BLOCK_MEMBER_RE = re.compile(
    r"\A\s*(?P<type>(?P<base>float16_t|int16_t|uint16_t|int64_t|uint64_t|float|int|uint|bool)(?P<width>[1-4])?)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*;\s*\Z",
    re.IGNORECASE,
)
HLSL_STRUCTURED_VALUE_RE = re.compile(
    r"\A(?:RW)?StructuredBuffer\s*<\s*"
    r"(?P<type>(?P<base>float16_t|int16_t|uint16_t|int64_t|uint64_t|float|int|uint|bool)(?P<width>[1-4])?)\s*>\Z",
    re.IGNORECASE,
)
HLSL_DISPATCH_INFO_BUFFER_RE = re.compile(r"\ACrossGLDispatchInfo_*\Z")
HLSL_DISPATCH_INFO_MEMBER_RE = re.compile(r"\AcrossglNumWorkGroups_*\Z")

SCALAR_PHYSICAL_TYPES = {
    "bfloat": "bfloat16",
    "short": "int16",
    "ushort": "uint16",
    "int16_t": "int16",
    "uint16_t": "uint16",
    "half": "float16",
    "float16_t": "float16",
    "char": "int8",
    "uchar": "uint8",
    "float": "float32",
    "int": "int32",
    "uint": "uint32",
    "int64_t": "int64",
    "uint64_t": "uint64",
}
SCALAR_PHYSICAL_SIZES = {
    "bfloat": 2,
    "short": 2,
    "ushort": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "float16_t": 2,
    "char": 1,
    "uchar": 1,
    "float": 4,
    "int": 4,
    "uint": 4,
    "int64_t": 8,
    "uint64_t": 8,
}

HLSL_ENTRY_STAGE_BY_NAME = {
    "VSMain": "vertex",
    "PSMain": "fragment",
    "CSMain": "compute",
    "GSMain": "geometry",
    "HSMain": "tessellation_control",
    "DSMain": "tessellation_evaluation",
    "ASMain": "task",
    "MSMain": "mesh",
}
HLSL_ENTRY_STAGE_BY_ATTR = {
    "vertex": "vertex",
    "pixel": "fragment",
    "fragment": "fragment",
    "compute": "compute",
    "geometry": "geometry",
    "hull": "tessellation_control",
    "domain": "tessellation_evaluation",
    "amplification": "task",
    "mesh": "mesh",
    "raygeneration": "ray_generation",
    "intersection": "ray_intersection",
    "anyhit": "ray_any_hit",
    "closesthit": "ray_closest_hit",
    "miss": "ray_miss",
    "callable": "ray_callable",
}

HLSL_NON_DECLARATION_KEYWORDS = {
    "case",
    "catch",
    "do",
    "else",
    "for",
    "if",
    "return",
    "switch",
    "while",
}


def _iter_hlsl_function_declarations(
    source: str,
) -> Iterator[tuple[str, str]]:
    """Yield function names and attributes using a bounded declaration scan."""

    segment_start = 0
    index = 0
    while index < len(source):
        character = source[index]
        if character in {'"', "'"}:
            index = _skip_hlsl_quoted_text(source, index)
            continue
        if character in "{};":
            if character == "{":
                declaration = _parse_hlsl_function_declaration(
                    source[segment_start:index]
                )
                if declaration is not None:
                    yield declaration
            segment_start = index + 1
        index += 1


def _skip_hlsl_quoted_text(source: str, start: int) -> int:
    quote = source[start]
    index = start + 1
    while index < len(source):
        if source[index] == "\\":
            index += 2
            continue
        if source[index] == quote:
            return index + 1
        index += 1
    return len(source)


def _parse_hlsl_function_declaration(
    header: str,
) -> tuple[str, str] | None:
    header = _strip_hlsl_preprocessor_directives(header)
    parentheses = _hlsl_top_level_parentheses(header)
    if not parentheses:
        return None

    parameter_start, parameter_end = parentheses[-1]
    suffix = header[parameter_end + 1 :].strip()
    if suffix:
        if not suffix.startswith(":") or not _is_hlsl_identifier(suffix[1:].strip()):
            return None

    prefix = header[:parameter_start]
    name_end = len(prefix.rstrip())
    name_start = name_end
    while name_start and _is_hlsl_identifier_character(prefix[name_start - 1]):
        name_start -= 1
    name = prefix[name_start:name_end]
    if not _is_hlsl_identifier(name):
        return None
    if name_start == 0 or not prefix[name_start - 1].isspace():
        return None

    declaration_prefix = prefix[:name_start]
    attributes, type_prefix = _split_hlsl_attributes(declaration_prefix)
    if attributes is None or not _is_hlsl_type_prefix(type_prefix):
        return None
    return name, attributes


def _strip_hlsl_preprocessor_directives(header: str) -> str:
    declaration_lines = []
    in_continuation = False
    for line in header.splitlines(keepends=True):
        stripped = line.lstrip()
        if in_continuation or stripped.startswith("#"):
            in_continuation = line.rstrip().endswith("\\")
            continue
        declaration_lines.append(line)
    return "".join(declaration_lines)


def _hlsl_top_level_parentheses(header: str) -> list[tuple[int, int]] | None:
    pairs = []
    parentheses = []
    square_depth = 0
    index = 0
    while index < len(header):
        character = header[index]
        if character in {'"', "'"}:
            index = _skip_hlsl_quoted_text(header, index)
            continue
        if character == "[":
            square_depth += 1
        elif character == "]":
            if square_depth == 0:
                return None
            square_depth -= 1
        elif square_depth == 0 and character == "(":
            parentheses.append(index)
        elif square_depth == 0 and character == ")":
            if not parentheses:
                return None
            start = parentheses.pop()
            if not parentheses:
                pairs.append((start, index))
        index += 1
    if square_depth or parentheses:
        return None
    return pairs


def _split_hlsl_attributes(prefix: str) -> tuple[str | None, str]:
    attributes = []
    type_characters = []
    attribute_start = None
    square_depth = 0
    index = 0
    while index < len(prefix):
        character = prefix[index]
        if character in {'"', "'"}:
            quoted_end = _skip_hlsl_quoted_text(prefix, index)
            if square_depth == 0:
                type_characters.append(prefix[index:quoted_end])
            index = quoted_end
            continue
        if character == "[":
            if square_depth == 0:
                attribute_start = index
            square_depth += 1
        elif character == "]":
            if square_depth == 0:
                return None, ""
            square_depth -= 1
            if square_depth == 0 and attribute_start is not None:
                attribute = prefix[attribute_start : index + 1]
                if not _is_balanced_hlsl_attribute(attribute):
                    return None, ""
                attributes.append(attribute)
                attribute_start = None
        elif square_depth == 0:
            type_characters.append(character)
        index += 1
    if square_depth:
        return None, ""
    return " ".join(attributes), "".join(type_characters)


def _is_balanced_hlsl_attribute(attribute: str) -> bool:
    parentheses = 0
    index = 0
    while index < len(attribute):
        character = attribute[index]
        if character in {'"', "'"}:
            quoted_end = _skip_hlsl_quoted_text(attribute, index)
            if quoted_end == len(attribute) and attribute[-1] != character:
                return False
            index = quoted_end
            continue
        if character == "(":
            parentheses += 1
        elif character == ")":
            if parentheses == 0:
                return False
            parentheses -= 1
        index += 1
    return parentheses == 0


def _is_hlsl_type_prefix(prefix: str) -> bool:
    stripped = prefix.strip()
    if not stripped:
        return False
    allowed_punctuation = {":", "<", ">", ",", "*", "&"}
    if any(
        not (
            character.isalnum()
            or character == "_"
            or character.isspace()
            or character in allowed_punctuation
        )
        for character in stripped
    ):
        return False
    identifiers = re.findall(r"[A-Za-z_]\w*", stripped)
    return bool(identifiers) and identifiers[0] not in HLSL_NON_DECLARATION_KEYWORDS


def _is_hlsl_identifier(value: str) -> bool:
    return (
        bool(value)
        and (value[0].isalpha() or value[0] == "_")
        and all(_is_hlsl_identifier_character(character) for character in value[1:])
    )


def _is_hlsl_identifier_character(character: str) -> bool:
    return character.isalnum() or character == "_"


_HLSL_GRAPHICS_ENTRY = re.compile(
    r"^[ \t]*// (Vertex|Fragment) Shader[ \t]*\r?\n([^{};/#]+)\{", re.M
)
_HLSL_GRAPHICS_NAME = re.compile(r"([VP]SMain)(?:_(?:[2-9]|[1-9][0-9]+))?")


def hlsl_graphics_source(source: str) -> tuple[str, dict[str, str]]:
    """Return comment-free HLSL and the entries of stages with numbered graphics functions.

    The DirectX generator writes a stage heading immediately before each definition.
    It allocates names starting at VSMain or PSMain and adds _2, _3, ... for
    additional entries or when an ordinary helper already owns the base name.
    """
    visible = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    text = re.sub(r"//.*", " ", visible)
    if "VSMain_" not in text and "PSMain_" not in text:
        return text, {}
    entries = {}
    for match in _HLSL_GRAPHICS_ENTRY.finditer(visible):
        declaration = _parse_hlsl_function_declaration(match[2])
        if declaration is None:
            continue
        name, attributes = declaration
        if HLSL_SHADER_ATTR_RE.search(attributes) or HLSL_NUMTHREADS_RE.search(
            attributes
        ):
            continue
        stem = _HLSL_GRAPHICS_NAME.fullmatch(name)
        stage = match[1].lower()
        if stem and HLSL_ENTRY_STAGE_BY_NAME[stem[1]] == stage:
            entries[name] = stage
    if not entries:
        return text, {}
    # DXC selects by name. A heading on one overload cannot identify the entry.
    counts = Counter(name for name, _ in _iter_hlsl_function_declarations(text))
    unique = {name: stage for name, stage in entries.items() if counts[name] == 1}
    numbered = {stage for name, stage in unique.items() if "_" in name}
    return text, {name: stage for name, stage in unique.items() if stage in numbered}


def _reflect_hlsl_source(
    artifact_path: Path, *, artifact_format: str, stage: str | None
) -> dict[str, Any]:
    raw_source = _read_text(artifact_path)
    try:
        storage_contracts = parse_resource_storage_header(raw_source)
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser="directx-reflection",
            artifact_format=artifact_format,
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    str(exc),
                    severity="error",
                    details={"contract": "resource-storage"},
                ),
            ),
        )
    source, graphics = hlsl_graphics_source(raw_source)
    struct_declarations = _scalar_struct_declarations(source)
    entry_points = []
    for name, attributes in _iter_hlsl_function_declarations(source):
        reflected_stage = _hlsl_entry_stage(name, attributes, stage, graphics)
        if reflected_stage is None:
            continue
        execution_config = {}
        thread_match = HLSL_NUMTHREADS_RE.search(attributes)
        if thread_match:
            operands = [thread_match.group(index) for index in (1, 2, 3)]
            execution_config = hlsl_host_chosen_execution_config(
                operands, entry=name
            ) or {"numthreads": [_literal_value(operand) for operand in operands]}
        entry_points.append(
            {
                "name": name,
                "stage": reflected_stage,
                "executionConfig": execution_config,
            }
        )

    resources = []
    for match in HLSL_CBUFFER_RE.finditer(source):
        set_number, binding = _parse_register(match.group("register"))
        resource = {
            "name": match.group("name"),
            "kind": "constant-buffer",
            "type": match.group("name"),
            "set": set_number,
            "binding": binding,
            "access": "read",
        }
        body = _braced_body(source, match.end() - 1)
        scalar_layout = _hlsl_value_block_layout(match.group("kind"), body)
        if scalar_layout is not None:
            resource["scalarLayout"] = scalar_layout
            execution_input = _hlsl_execution_input_contract(
                match.group("name"), scalar_layout
            )
            if execution_input is not None:
                resource["provenance"] = {
                    "kind": "generated-execution-input",
                    "executionInput": execution_input,
                }
        resources.append(resource)
    for match in HLSL_RESOURCE_RE.finditer(source):
        type_name = " ".join(match.group("type").split())
        set_number, binding = _parse_register(match.group("register"))
        resource = {
            "name": match.group("name"),
            "kind": _hlsl_resource_kind(type_name),
            "type": type_name,
            "set": set_number,
            "binding": binding,
            "access": _hlsl_resource_access(type_name),
        }
        scalar_layout = _hlsl_structured_value_layout(type_name)
        if scalar_layout is None:
            struct_match = re.fullmatch(
                r"(?:RW)?StructuredBuffer\s*<\s*([A-Za-z_]\w*)\s*>", type_name
            )
            if struct_match is not None:
                scalar_layout = _struct_buffer_layout(
                    struct_match.group(1),
                    struct_declarations,
                    storage_layout="hlsl-structured-buffer",
                )
                if scalar_layout is None:
                    scalar_layout = hlsl_record_layout(struct_match.group(1), source)
        if scalar_layout is None:
            constant_match = re.fullmatch(
                r"ConstantBuffer\s*<\s*([A-Za-z_]\w*)\s*>", type_name
            )
            if constant_match is not None:
                scalar_layout = _hlsl_constant_buffer_record_layout(
                    constant_match.group(1), struct_declarations
                )
        if scalar_layout is not None:
            resource["scalarLayout"] = scalar_layout
        resources.append(resource)

    try:
        apply_resource_storage(resources, storage_contracts)
    except ValueError as exc:
        return empty_host_interface_record(
            "failed",
            parser="directx-reflection",
            artifact_format=artifact_format,
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_PARSE_FAILED,
                    str(exc),
                    severity="error",
                    details={"contract": "resource-storage"},
                ),
            ),
        )

    _reflect_buffer_requirements(
        source,
        target="directx",
        entry_points=entry_points,
        resources=resources,
        resource_names={
            resource["name"]: resource["name"]
            for resource in resources
            if resource.get("scalarLayout", {}).get("runtimeSized") is True
        },
    )
    # A specialization constant without a default reads a host macro behind an #error guard
    # (crosstl.translator.codegen.hlsl_specialization_macros); it is required, not a plain constant.
    specialization_constants = []
    specialization_spans = []
    for match in HLSL_SPECIALIZATION_MACRO_RE.finditer(source):
        specialization_spans.append(match.span())
        specialization_constants.append(
            {
                "name": match.group("name"),
                "kind": "preprocessor-macro",
                "id": _int_value(match.group("id")),
                "macro": match.group("macro"),
                "dtype": match.group("type"),
                "sourceType": match.group("type"),
                "required": True,
                "overridden": False,
                "overrideStatus": "not-overridden",
                "status": "required",
                "source": "hlsl.preprocessor_macro",
            }
        )
    constants = [
        {
            "name": match.group("name"),
            "kind": "scalar-constant",
            "dtype": match.group("type"),
            "value": _literal_value(match.group("value")),
            "required": False,
            "source": "hlsl.const",
        }
        for match in HLSL_CONSTANT_RE.finditer(source)
        if not any(start <= match.start() < end for start, end in specialization_spans)
    ]
    # A thread-group dimension can name a constant, as one that a specialization constant sets does.
    values = {constant["name"]: constant["value"] for constant in constants}
    for entry in entry_points:
        operands = entry["executionConfig"].get("numthreads")
        if operands:
            entry["executionConfig"]["numthreads"] = [
                values.get(operand, operand) if isinstance(operand, str) else operand
                for operand in operands
            ]
    return _finalize_reflection(
        parser="directx-reflection",
        artifact_format=artifact_format,
        entry_points=entry_points,
        resources=resources,
        constants=constants,
        specialization_constants=specialization_constants,
        diagnostics=[],
        users=source_users(source, [entry["name"] for entry in entry_points]),
    )


def _hlsl_entry_stage(
    name: str, attributes: str, stage: str | None, graphics: Mapping[str, str]
) -> str | None:
    shader_match = HLSL_SHADER_ATTR_RE.search(attributes)
    if shader_match:
        return HLSL_ENTRY_STAGE_BY_ATTR.get(shader_match.group(1).lower())
    if HLSL_NUMTHREADS_RE.search(attributes):
        return "compute"
    if name in graphics:
        return graphics[name]
    if name in HLSL_ENTRY_STAGE_BY_NAME:
        conventional = HLSL_ENTRY_STAGE_BY_NAME[name]
        return None if conventional in graphics.values() else conventional
    if name == "main" and stage:
        return _stage_name(stage)
    return None


def _reflect_buffer_requirements(
    source: str,
    *,
    target: str,
    entry_points: Sequence[Mapping[str, Any]],
    resources: Sequence[dict[str, Any]],
    resource_names: Mapping[str, str],
) -> None:
    requirements = source_buffer_minimum_elements(
        source,
        target=target,
        entry_points=[entry["name"] for entry in entry_points],
        resource_names=resource_names,
    )
    for resource in resources:
        count = requirements.get(resource["name"])
        layout = resource.get("scalarLayout")
        if count is None or layout is None:
            continue
        size = (
            layout["memberOffsetBytes"]
            + (count - 1) * layout["elementStrideBytes"]
            + layout["elementSizeBytes"]
        )
        if 0 < size <= MAX_BINDING_SIZE:
            layout["minimumBindingSizeBytes"] = size


def _hlsl_resource_kind(type_name: str) -> str:
    lowered = type_name.lower()
    if "sampler" in lowered:
        return "sampler"
    if "texture" in lowered:
        return "storage-texture" if lowered.startswith("rw") else "texture"
    if "constantbuffer" in lowered:
        return "constant-buffer"
    return "buffer"


def _hlsl_resource_access(type_name: str) -> str | None:
    lowered = type_name.lower()
    if lowered.startswith("rw"):
        return "read_write"
    if "buffer" in lowered or "texture" in lowered:
        return "read"
    return None


def _braced_body(source: str, opening_brace: int) -> str | None:
    if opening_brace < 0 or opening_brace >= len(source):
        return None
    if source[opening_brace] != "{":
        return None
    depth = 0
    for index in range(opening_brace, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return source[opening_brace + 1 : index]
    return None


def _hlsl_value_block_layout(
    block_kind: str, body: str | None
) -> dict[str, Any] | None:
    if block_kind.lower() != "cbuffer" or body is None:
        return None
    match = HLSL_VALUE_BLOCK_MEMBER_RE.fullmatch(body)
    if match is None:
        return None
    base_type = match.group("base")
    vector_width = int(match.group("width") or 1)
    if base_type.lower() in {"int64_t", "uint64_t"} and vector_width != 1:
        return None
    return _physical_value_layout(
        base_type,
        vector_width=vector_width,
        member_name=match.group("name"),
        storage_layout="hlsl-constant-buffer",
        alignment_bytes=16,
        runtime_sized=False,
        block_size_bytes=16,
    )


def _hlsl_constant_buffer_record_layout(
    type_name: str,
    declarations: Mapping[str, list[tuple[str, str, int | None]]],
) -> dict[str, Any] | None:
    """Lay out ``ConstantBuffer<T>`` for a struct of scalars and scalar arrays."""
    members = declarations.get(type_name)
    if members is None:
        return None
    try:
        return hlsl_constant_buffer_block_layout(
            type_name,
            [
                (base, name) if extent is None else (base, name, extent)
                for base, name, extent in members
            ],
        )
    except ValueError:
        return None


STRUCT_ARRAY_EXTENT_TOKEN_RE = re.compile(
    r"\s*(?:(?P<literal>[0-9][0-9A-Za-z']*)|(?P<op>[-+*()]))"
)


def _struct_array_extent(text: str) -> int | None:
    """Evaluate a literal fixed array extent such as ``4`` or ``(2 + 2)``.

    Generated declarations spell template-dependent extents as literal
    arithmetic. Anything else, including named constants, is left unproven.
    """
    tokens = []
    position = 0
    while position < len(text):
        match = STRUCT_ARRAY_EXTENT_TOKEN_RE.match(text, position)
        if match is None or match.end() == position:
            if text[position:].strip():
                return None
            break
        position = match.end()
        if match.group("literal") is not None:
            try:
                tokens.append(parse_c_family_integral_literal(match.group("literal")))
            except CFamilyIntegralLiteralError:
                return None
        else:
            tokens.append(match.group("op"))
    if not tokens or len(tokens) > 32:
        return None
    index = 0

    def factor() -> int:
        nonlocal index
        if index >= len(tokens):
            raise ValueError("incomplete extent")
        token = tokens[index]
        index += 1
        if isinstance(token, int):
            return token
        if token != "(":
            raise ValueError("unexpected extent token")
        value = expression()
        if index >= len(tokens) or tokens[index] != ")":
            raise ValueError("unbalanced extent")
        index += 1
        return value

    def term() -> int:
        nonlocal index
        value = factor()
        while index < len(tokens) and tokens[index] == "*":
            index += 1
            value *= factor()
        return value

    def expression() -> int:
        nonlocal index
        value = term()
        while index < len(tokens) and tokens[index] in {"+", "-"}:
            operator = tokens[index]
            index += 1
            value = value + term() if operator == "+" else value - term()
        return value

    try:
        value = expression()
    except ValueError:
        return None
    if index != len(tokens) or not 1 <= value <= MAX_STORAGE_RECORD_ARRAY_LENGTH:
        return None
    return value


MAX_RECORD_FIELDS = 1024
STRUCT_DATA_MEMBER_RE = re.compile(
    r"\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*(?:\[([^\[\]{};]*)\])?\s*;"
)
# A non-virtual member function definition: plain specifiers and return type
# words, a name or ``operator`` spelling, one flat parameter list, Metal
# address-space and ``const`` qualifiers, then its braced body. Constructors
# with member initializer lists, templates and declarations without a body do
# not match, so structs holding them keep an unproven layout.
METAL_MEMBER_FUNCTION_HEADER_RE = re.compile(
    r"\s*(?:[A-Za-z_]\w*\s*[*&]*\s+)*?"
    r"(?:operator\b[^(){};:<>]*?|[A-Za-z_]\w*)"
    r"\s*\([^(){};]*\)"
    r"(?:\s*\b(?:const|thread|threadgroup|device|constant|noexcept)\b)*\s*\{"
)
METAL_MEMBER_FUNCTION_EXCLUDED_WORDS = frozenset({"virtual", "template", "friend"})


def _metal_member_function_end(body: str, position: int) -> int | None:
    """End of the member function definition at ``position``, if one is there.

    Non-virtual member functions do not occupy storage, so they leave the
    data members' layout unchanged.
    """
    header = METAL_MEMBER_FUNCTION_HEADER_RE.match(body, position)
    if header is None:
        return None
    words = set(re.findall(r"[A-Za-z_]\w*", header.group(0)))
    if words & METAL_MEMBER_FUNCTION_EXCLUDED_WORDS:
        return None
    function_body = _braced_body(body, header.end() - 1)
    if function_body is None:
        return None
    end = header.end() + len(function_body) + 1
    trailing = re.compile(r"\s*;").match(body, end)
    return trailing.end() if trailing is not None else end


def _scalar_struct_declarations(
    source: str,
    *,
    member_functions: bool = False,
) -> dict[str, list[tuple[str, str, int | None]]]:
    """Structs whose bodies are plain data members, scalar or of a struct declared before them.

    With ``member_functions`` (Metal), member function definitions between the
    data members are skipped: they do not change the layout.
    """
    declarations = {}
    seen = set()
    for match in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", source):
        name = match.group(1)
        if name in seen:
            declarations.pop(name, None)
            continue
        seen.add(name)
        body = _braced_body(source, match.end() - 1)
        if body is None:
            continue
        if re.compile(r"\s*;").match(source, match.end() + len(body) + 1) is None:
            continue
        members = []
        position = 0
        while True:
            member = STRUCT_DATA_MEMBER_RE.match(body, position)
            if member is not None:
                extent = None
                if member.group(3) is not None:
                    extent = _struct_array_extent(member.group(3))
                    if extent is None:
                        break
                members.append((member.group(1), member.group(2), extent))
                position = member.end()
                continue
            if member_functions:
                end = _metal_member_function_end(body, position)
                if end is not None:
                    position = end
                    continue
            break
        if body[position:].strip() or not 1 <= len(members) <= 64:
            continue
        types = {member[0] for member in members}
        names = {member[1] for member in members}
        if not types <= SCALAR_PHYSICAL_TYPES.keys() | {"bool"} | declarations.keys():
            continue
        if len(names) != len(members):
            continue
        declarations[name] = members
    return declarations


def _record_field_declarations(
    members: Sequence[tuple[str, str, int | None]],
    declarations: Mapping[str, list[tuple[str, str, int | None]]],
    remaining: list[int] | None = None,
) -> list[tuple]:
    """``members`` with the fields of each nested struct spelled out, at most ``MAX_RECORD_FIELDS`` in all."""
    remaining = [MAX_RECORD_FIELDS] if remaining is None else remaining
    remaining[0] -= len(members)
    if remaining[0] < 0:
        raise ValueError("Storage record has too many nested fields.")
    fields = []
    for base, name, extent in members:
        nested = declarations.get(base)
        if nested is None:
            fields.append((base, name, extent))
        else:
            nested = _record_field_declarations(nested, declarations, remaining)
            fields.append((base, name, extent, nested))
    return fields


def _struct_buffer_layout(
    type_name: str,
    declarations: Mapping[str, list[tuple[str, str, int | None]]],
    *,
    storage_layout: str,
    member_name: str | None = None,
) -> dict[str, Any] | None:
    members = declarations.get(type_name)
    if members is None:
        return None
    if len({base for base, _, _ in members}) != 1 or any(
        base == "bool" or base in declarations or extent is not None
        for base, _, extent in members
    ):
        try:
            layout = storage_record_layout(
                type_name,
                _record_field_declarations(members, declarations),
                storage_layout=storage_layout,
            )
        except ValueError:
            return None
        if member_name is not None:
            layout["memberName"] = member_name
        return layout
    scalar_type = members[0][0]
    if (
        scalar_type in {"char", "uchar", "bfloat", "short", "ushort"}
        and storage_layout != "metal-buffer"
    ):
        return None
    if scalar_type in {
        "half",
        "float16_t",
        "int16_t",
        "uint16_t",
    } and storage_layout != (
        "metal-buffer" if scalar_type == "half" else "hlsl-structured-buffer"
    ):
        return None
    scalar_size = SCALAR_PHYSICAL_SIZES[scalar_type]
    layout = {
        "physicalType": type_name,
        "elementType": SCALAR_PHYSICAL_TYPES[scalar_type],
        "elementSizeBytes": scalar_size * len(members),
        "elementStrideBytes": scalar_size * len(members),
        "alignmentBytes": scalar_size,
        "memberOffsetBytes": 0,
        "storageLayout": storage_layout,
        "runtimeSized": True,
        "componentCount": len(members),
        "structMembers": [
            {"name": name, "physicalType": base, "offsetBytes": index * scalar_size}
            for index, (base, name, _) in enumerate(members)
        ],
    }
    if member_name is not None:
        layout["memberName"] = member_name
    return layout


def _hlsl_structured_value_layout(type_name: str) -> dict[str, Any] | None:
    match = HLSL_STRUCTURED_VALUE_RE.fullmatch(type_name)
    if match is None:
        return None
    base_type = match.group("base")
    vector_width = int(match.group("width") or 1)
    if base_type.lower() in {"int64_t", "uint64_t"} and vector_width != 1:
        return None
    return _physical_value_layout(
        base_type,
        vector_width=vector_width,
        storage_layout="hlsl-structured-buffer",
        alignment_bytes=2 if base_type in {"float16_t", "int16_t", "uint16_t"} else 4,
        runtime_sized=True,
    )


def _hlsl_execution_input_contract(
    buffer_name: str, layout: Mapping[str, Any]
) -> dict[str, Any] | None:
    member_name = layout.get("memberName")
    if (
        HLSL_DISPATCH_INFO_BUFFER_RE.fullmatch(buffer_name) is None
        or not isinstance(member_name, str)
        or HLSL_DISPATCH_INFO_MEMBER_RE.fullmatch(member_name) is None
        or layout.get("physicalType") != "uint3"
        or layout.get("vectorWidth") != 3
        or layout.get("storageLayout") != "hlsl-constant-buffer"
    ):
        return None
    return {
        "kind": "dispatch-workgroup-count",
        "valueSource": "dispatch.workgroupCount",
        "coordinateSpace": "physical",
        "dimensions": 3,
        "memberName": member_name,
    }


GLSL_LAYOUT_RE = re.compile(r"layout\s*\((?P<layout>[^)]*)\)\s*", re.IGNORECASE)
GLSL_DESCRIPTOR_BINDING_RE = re.compile(
    rf"\b{DESCRIPTOR_BINDING_MACRO}\(\s*\d+\s*,\s*\d+\s*,\s*(?P<opengl>\d+)\s*\)"
)
GLSL_LOCAL_SIZE_RE = re.compile(
    r"layout\s*\((?P<layout>[^)]*local_size_[^)]*)\)\s*in\s*;",
    re.IGNORECASE,
)
GLSL_MAIN_RE = re.compile(r"\bvoid\s+main\s*\(", re.IGNORECASE)
GLSL_BLOCK_RESOURCE_RE = re.compile(
    r"(?:layout\s*\((?P<layout>[^)]*)\)\s*)?"
    r"(?P<qualifiers>(?:(?:readonly|writeonly|coherent|restrict|volatile)\s+)*)"
    r"(?P<storage>uniform|buffer)\s+"
    r"(?P<block>[A-Za-z_]\w*)\s*\{(?P<body>[^}]*)\}\s*"
    r"(?P<name>[A-Za-z_]\w*)?\s*;",
    re.IGNORECASE | re.DOTALL,
)
GLSL_VALUE_BLOCK_MEMBER_RE = re.compile(
    r"\A\s*(?P<type>[A-Za-z_]\w*)\s+"
    r"(?P<name>[A-Za-z_]\w*)"
    r"(?P<runtime_array>\s*\[\s*\])?\s*;\s*\Z",
    re.IGNORECASE,
)
GLSL_VECTOR_VALUE_RE = re.compile(
    r"\A(?P<family>vec|ivec|uvec|bvec|i64vec|u64vec)(?P<width>[2-4])\Z",
    re.IGNORECASE,
)
GLSL_VECTOR_BASE_TYPES = {
    "vec": "float",
    "ivec": "int",
    "uvec": "uint",
    "bvec": "bool",
    "i64vec": "int64_t",
    "u64vec": "uint64_t",
}
GLSL_RESOURCE_RE = re.compile(
    r"(?:layout\s*\((?P<layout>[^)]*)\)\s*)?"
    r"(?P<qualifiers>(?:(?:readonly|writeonly|coherent|restrict|volatile)\s+)*)"
    r"(?P<storage>uniform|buffer)\s+"
    r"(?P<type>[A-Za-z_]\w*(?:\s*<[^;]+>)?)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*;",
    re.IGNORECASE,
)
GLSL_SPEC_CONSTANT_RE = re.compile(
    r"layout\s*\((?P<layout>[^)]*constant_id[^)]*)\)\s*"
    r"const\s+(?P<type>[A-Za-z_]\w*)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>[^;]+);",
    re.IGNORECASE,
)
GLSL_SCALAR_CONSTANT_RE = re.compile(
    r"(?<!layout\s)\bconst\s+(?P<type>bool|int|uint|float|double)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>[^;]+);",
    re.IGNORECASE,
)


def _expand_opengl_descriptor_bindings(source: str) -> str:
    """Spell each Vulkan/OpenGL binding macro of a non-zero descriptor set as the OpenGL ``binding = N`` it means.

    GLSL output places a resource of another descriptor set with ``CROSSGL_BINDING(set, vulkan, opengl)``, which
    expands to ``binding = opengl`` unless ``VULKAN`` is defined (``glsl_vulkan_descriptor_sets``).
    """
    return GLSL_DESCRIPTOR_BINDING_RE.sub(
        lambda match: f"binding = {match.group('opengl')}", source
    )


def _reflect_glsl_source(
    artifact_path: Path,
    *,
    parser: str,
    artifact_format: str,
    stage: str | None,
) -> dict[str, Any]:
    raw_source = _read_text(artifact_path)
    reflected_stage = _stage_name(stage) or _glsl_stage_from_source(
        raw_source, artifact_path
    )
    source = _expand_opengl_descriptor_bindings(_strip_comments(raw_source))
    struct_declarations = _scalar_struct_declarations(source)
    execution_config = glsl_execution_config(
        [
            _parse_layout(match.group("layout"))
            for match in GLSL_LOCAL_SIZE_RE.finditer(source)
        ],
        entry="main",
    )
    entry_points = []
    if GLSL_MAIN_RE.search(source):
        entry_points.append(
            {
                "name": "main",
                "stage": reflected_stage,
                "executionConfig": execution_config,
            }
        )

    resources = []
    occupied_spans = []
    resource_names = {}
    diagnostics = []
    for match in GLSL_BLOCK_RESOURCE_RE.finditer(source):
        occupied_spans.append(match.span())
        layout = _parse_layout(match.group("layout"))
        storage = match.group("storage").lower()
        qualifiers = match.group("qualifiers") or ""
        name = match.group("name") or match.group("block")
        resource = {
            "name": name,
            "kind": "constant-buffer" if storage == "uniform" else "buffer",
            "type": match.group("block"),
            "set": _layout_int(layout, ("set", "descriptor_set"), default=0),
            "binding": _layout_int(layout, ("binding",)),
            "access": _glsl_access(storage, qualifiers),
        }
        scalar_layout = _glsl_scalar_block_layout(
            storage=storage,
            layout_text=match.group("layout"),
            body=match.group("body"),
        )
        if storage == "uniform":
            layout_parts = (match.group("layout") or "").split(",")
            qualifiers = {part.strip() for part in layout_parts if "=" not in part}
            if (
                qualifiers != {"std140"}
                or not set(layout) <= {"binding", "set", "descriptor_set"}
                or source[: match.start()].rstrip().endswith(")")
            ):
                scalar_layout = None
            elif scalar_layout is None:
                scalar_layout = _glsl_aggregate_block_layout(
                    match.group("block"), match.group("body")
                )
            if scalar_layout is None:
                diagnostics.append(
                    ReflectionDiagnostic(
                        REFLECTION_INCOMPLETE_OUTPUT,
                        "Uniform block layout requires explicit std140 scalar/vector "
                        "members or fixed-length arrays of them; matrices, nested "
                        "types, runtime-sized arrays and member qualifiers require "
                        "additional physical-layout support.",
                        details={
                            "resource": name,
                            "reasonKind": "uniform-block-layout-unsupported",
                        },
                    )
                )
        if scalar_layout is None and storage == "buffer":
            member = GLSL_VALUE_BLOCK_MEMBER_RE.fullmatch(match.group("body"))
            qualifiers = {
                part.strip()
                for part in (match.group("layout") or "").split(",")
                if "=" not in part
            }
            if (
                member is not None
                and member.group("runtime_array")
                and qualifiers == {"std430"}
                and set(layout) <= {"binding", "set", "descriptor_set"}
                and not source[: match.start()].rstrip().endswith(")")
            ):
                scalar_layout = _struct_buffer_layout(
                    member.group("type"),
                    struct_declarations,
                    storage_layout="std430",
                    member_name=member.group("name"),
                )
        if scalar_layout is not None:
            resource["scalarLayout"] = scalar_layout
            if scalar_layout.get("runtimeSized") is True:
                member = scalar_layout["memberName"]
                source_name = f"{name}.{member}" if match.group("name") else member
                resource_names[source_name] = name
        resources.append(resource)
    for header in re.finditer(r"\buniform\s+([A-Za-z_]\w*)\s*\{", source):
        if not any(start <= header.start() < end for start, end in occupied_spans):
            diagnostics.append(
                ReflectionDiagnostic(
                    REFLECTION_INCOMPLETE_OUTPUT,
                    "Uniform block declaration cannot be reflected; block arrays "
                    "and nested declarations require additional physical-layout support.",
                    details={
                        "resource": header[1],
                        "reasonKind": "uniform-block-layout-unsupported",
                    },
                )
            )
    for match in GLSL_RESOURCE_RE.finditer(source):
        if any(start <= match.start() < end for start, end in occupied_spans):
            continue
        layout = _parse_layout(match.group("layout"))
        storage = match.group("storage").lower()
        type_name = " ".join(match.group("type").split())
        resources.append(
            {
                "name": match.group("name"),
                "kind": _glsl_resource_kind(storage, type_name),
                "type": type_name,
                "set": _layout_int(layout, ("set", "descriptor_set"), default=0),
                "binding": _layout_int(layout, ("binding",)),
                "access": _glsl_access(storage, match.group("qualifiers") or ""),
            }
        )

    _reflect_buffer_requirements(
        source,
        target="opengl",
        entry_points=entry_points,
        resources=resources,
        resource_names=resource_names,
    )
    constants = []
    specialization_constants = []
    spec_spans = []
    for match in GLSL_SPEC_CONSTANT_RE.finditer(source):
        spec_spans.append(match.span())
        layout = _parse_layout(match.group("layout"))
        source_type = match.group("type")
        default_value = _literal_value(match.group("value"))
        specialization_constants.append(
            {
                "name": match.group("name"),
                "kind": "specialization-constant",
                "id": _layout_int(layout, ("constant_id",)),
                "dtype": source_type,
                "sourceType": source_type,
                "default": default_value,
                "defaultValue": default_value,
                "required": False,
                "overridden": False,
                "overrideStatus": "not-overridden",
                "status": "defaulted",
                "source": "glsl.layout.constant_id",
            }
        )
    for match in GLSL_SCALAR_CONSTANT_RE.finditer(source):
        if any(start <= match.start() < end for start, end in spec_spans):
            continue
        constants.append(
            {
                "name": match.group("name"),
                "kind": "scalar-constant",
                "dtype": match.group("type"),
                "value": _literal_value(match.group("value")),
                "required": False,
                "source": "glsl.const",
            }
        )

    return _finalize_reflection(
        parser=parser,
        artifact_format=artifact_format,
        entry_points=entry_points,
        resources=resources,
        constants=constants,
        specialization_constants=specialization_constants,
        diagnostics=diagnostics,
    )


def _glsl_stage_from_source(source: str, artifact_path: Path) -> str | None:
    suffix = artifact_path.suffix.lower()
    suffix_stage = {
        ".vert": "vertex",
        ".frag": "fragment",
        ".comp": "compute",
        ".geom": "geometry",
        ".tesc": "tessellation_control",
        ".tese": "tessellation_evaluation",
    }.get(suffix)
    if suffix_stage:
        return suffix_stage
    lowered = source.lower()
    if "vertex shader" in lowered:
        return "vertex"
    if "fragment shader" in lowered or "pixel shader" in lowered:
        return "fragment"
    if "compute shader" in lowered:
        return "compute"
    if "local_size_" in lowered or "gl_globalinvocationid" in lowered:
        return "compute"
    if "gl_position" in lowered:
        return "vertex"
    if "gl_fragcoord" in lowered or "gl_fragcolor" in lowered:
        return "fragment"
    return None


def _parse_layout(layout: str | None) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not layout:
        return values
    for part in layout.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        values[key.strip()] = _literal_value(value)
    return values


def _glsl_value_type_shape(type_name: str) -> tuple[str, int] | None:
    normalized_type = type_name.lower()
    if normalized_type in {
        "half",
        "float16_t",
        "bfloat",
        "short",
        "ushort",
        "int16_t",
        "uint16_t",
    }:
        return None
    if normalized_type in SCALAR_PHYSICAL_TYPES or normalized_type == "bool":
        return normalized_type, 1
    vector_match = GLSL_VECTOR_VALUE_RE.fullmatch(normalized_type)
    if vector_match is None:
        return None
    return (
        GLSL_VECTOR_BASE_TYPES[vector_match.group("family").lower()],
        int(vector_match.group("width")),
    )


def _glsl_aggregate_block_layout(type_name: str, body: str) -> dict[str, Any] | None:
    declarations = []
    # Full-match every declaration so unsupported syntax never becomes a partial layout.
    parts = body.strip().split(";")
    if parts[-1].strip():
        return None
    for part in parts[:-1]:
        match = re.fullmatch(
            r"\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*(?:\[([^\[\]{};]*)\])?\s*", part
        )
        if match is None:
            return None
        if match[3] is None:
            declarations.append((match[1], match[2]))
            continue
        # Only literal extents are proven; runtime-sized arrays stay unsupported.
        extent = _struct_array_extent(match[3])
        if extent is None:
            return None
        declarations.append((match[1], match[2], extent))
    try:
        return std140_block_layout(type_name, declarations)
    except ValueError:
        return None


def _glsl_scalar_block_layout(
    *, storage: str, layout_text: str | None, body: str
) -> dict[str, Any] | None:
    match = GLSL_VALUE_BLOCK_MEMBER_RE.fullmatch(body)
    if match is None:
        return None
    value_shape = _glsl_value_type_shape(match.group("type"))
    if value_shape is None:
        return None
    base_type, vector_width = value_shape
    normalized_base_type = "uint" if base_type == "bool" else base_type
    component_size_bytes = SCALAR_PHYSICAL_SIZES[normalized_base_type]
    element_size_bytes = component_size_bytes * vector_width
    base_alignment_bytes = component_size_bytes
    if vector_width == 2:
        base_alignment_bytes *= 2
    elif vector_width in {3, 4}:
        base_alignment_bytes *= 4

    runtime_sized = match.group("runtime_array") is not None
    qualifiers = {
        part.strip().lower()
        for part in (layout_text or "").split(",")
        if "=" not in part
    }
    if storage == "uniform":
        if runtime_sized or "std140" not in qualifiers:
            return None
        block_alignment_bytes = max(16, base_alignment_bytes)
        block_size_bytes = (
            (element_size_bytes + block_alignment_bytes - 1)
            // block_alignment_bytes
            * block_alignment_bytes
        )
        return _physical_value_layout(
            base_type,
            vector_width=vector_width,
            member_name=match.group("name"),
            storage_layout="std140",
            alignment_bytes=block_alignment_bytes,
            runtime_sized=False,
            block_size_bytes=block_size_bytes,
        )
    if not runtime_sized or "std430" not in qualifiers:
        return None
    element_stride_bytes = (
        (element_size_bytes + base_alignment_bytes - 1)
        // base_alignment_bytes
        * base_alignment_bytes
    )
    return _physical_value_layout(
        base_type,
        vector_width=vector_width,
        member_name=match.group("name"),
        storage_layout="std430",
        alignment_bytes=base_alignment_bytes,
        runtime_sized=True,
        element_stride_bytes=element_stride_bytes,
    )


def _physical_value_layout(
    physical_type: str,
    *,
    vector_width: int = 1,
    storage_layout: str,
    alignment_bytes: int,
    runtime_sized: bool,
    member_name: str | None = None,
    block_size_bytes: int | None = None,
    element_stride_bytes: int | None = None,
) -> dict[str, Any]:
    normalized_type = physical_type.lower()
    metal_boolean = normalized_type == "bool" and storage_layout in {
        "metal-buffer",
        "metal-constant",
    }
    # HLSL and GLSL block-storage booleans occupy one 32-bit scalar slot.
    # Expose that physical representation to host loaders rather than a
    # language-level bool, which has no portable in-memory width.
    if normalized_type == "bool" and not metal_boolean:
        normalized_type = "uint"
    component_size_bytes = (
        1 if metal_boolean else SCALAR_PHYSICAL_SIZES[normalized_type]
    )
    element_size_bytes = component_size_bytes * vector_width
    layout: dict[str, Any] = {
        "physicalType": (
            normalized_type if vector_width == 1 else f"{normalized_type}{vector_width}"
        ),
        "elementType": (
            "bool" if metal_boolean else SCALAR_PHYSICAL_TYPES[normalized_type]
        ),
        "elementSizeBytes": element_size_bytes,
        "elementStrideBytes": (
            element_size_bytes if element_stride_bytes is None else element_stride_bytes
        ),
        "alignmentBytes": max(alignment_bytes, component_size_bytes),
        "memberOffsetBytes": 0,
        "storageLayout": storage_layout,
        "runtimeSized": runtime_sized,
    }
    if vector_width != 1:
        layout["vectorWidth"] = vector_width
    if member_name is not None:
        layout["memberName"] = member_name
    if block_size_bytes is not None:
        layout["blockSizeBytes"] = block_size_bytes
    return layout


def _layout_int(
    layout: Mapping[str, Any], names: Sequence[str], *, default: int | None = None
) -> int | None:
    for name in names:
        value = layout.get(name)
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            parsed = _int_value(value)
            if parsed is not None:
                return parsed
    return default


def _glsl_resource_kind(storage: str, type_name: str) -> str:
    lowered = type_name.lower()
    if storage == "buffer":
        return "buffer"
    if "sampler" in lowered:
        return "sampler" if lowered == "sampler" else "texture"
    if "image" in lowered:
        return "storage-texture"
    if "texture" in lowered:
        return "texture"
    return "uniform"


def _glsl_access(storage: str, qualifiers: str) -> str | None:
    lowered = qualifiers.lower()
    if "writeonly" in lowered:
        return "write"
    if "readonly" in lowered:
        return "read"
    if storage == "buffer":
        return "read_write"
    if storage == "uniform":
        return "read"
    return None


SPIRV_STAGE_BY_MODEL = {
    "Vertex": "vertex",
    "Fragment": "fragment",
    "GLCompute": "compute",
    "Geometry": "geometry",
    "TessellationControl": "tessellation_control",
    "TessellationEvaluation": "tessellation_evaluation",
    "MeshEXT": "mesh",
    "TaskEXT": "task",
    "RayGenerationKHR": "ray_generation",
    "IntersectionKHR": "ray_intersection",
    "AnyHitKHR": "ray_any_hit",
    "ClosestHitKHR": "ray_closest_hit",
    "MissKHR": "ray_miss",
    "CallableKHR": "ray_callable",
}


def _reflect_spirv_artifact(
    artifact_path: Path,
    *,
    artifact_format: str | None,
    tool_resolver: Callable[[str], str | None],
) -> dict[str, Any]:
    suffix = artifact_path.suffix.lower()
    if suffix == ".spvasm":
        source = _read_text(artifact_path)
        reflected_format = artifact_format or "SPIR-V assembly"
    elif suffix in {".spv", ".spirv"}:
        tool = tool_resolver("spirv-dis")
        reflected_format = artifact_format or "SPIR-V binary"
        if tool is None:
            return empty_host_interface_record(
                "unavailable",
                parser="spirv-reflection",
                source="compiled-artifact",
                artifact_format=reflected_format,
                diagnostics=(
                    ReflectionDiagnostic(
                        REFLECTION_TOOL_UNAVAILABLE,
                        "SPIR-V binary reflection requires spirv-dis.",
                        details={"tool": "spirv-dis", "path": str(artifact_path)},
                    ),
                ),
            )
        source = _spirv_disassemble(tool, artifact_path)
    else:
        return empty_host_interface_record(
            "unsupported",
            parser="spirv-reflection",
            source="compiled-artifact",
            artifact_format=artifact_format,
            diagnostics=(
                ReflectionDiagnostic(
                    REFLECTION_UNSUPPORTED_FORMAT,
                    "SPIR-V reflection supports .spvasm, .spv, and .spirv artifacts.",
                    details={"suffix": suffix, "path": str(artifact_path)},
                ),
            ),
        )
    record = _reflect_spirv_assembly(source, artifact_format=reflected_format)
    return _with_function_tables(source, record)


def _spirv_disassemble(tool: str, artifact_path: Path) -> str:
    result = subprocess.run(
        [tool, str(artifact_path), "-o", "-"],
        capture_output=True,
        text=True,
        check=False,
        timeout=REFLECTION_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or "spirv-dis failed")
    return result.stdout


def _reflect_spirv_assembly(source: str, *, artifact_format: str) -> dict[str, Any]:
    names: dict[str, str] = {}
    decorations: dict[str, dict[str, Any]] = {}
    pointer_types: dict[str, tuple[str, str | None]] = {}
    scalar_types: dict[str, str] = {}
    variables: dict[str, dict[str, Any]] = {}
    constants_by_id: dict[str, dict[str, Any]] = {}
    entry_points = []
    execution_modes: dict[str, dict[str, Any]] = {}
    composites: dict[str, list[str]] = {}

    for line in source.splitlines():
        tokens = _spirv_tokens(line)
        if not tokens:
            continue
        opcode = _spirv_opcode(tokens)
        if opcode is None:
            continue
        if opcode == "OpName" and len(tokens) >= 3:
            names[tokens[1]] = tokens[2]
        elif opcode == "OpDecorate" and len(tokens) >= 3:
            target = tokens[1]
            value = _literal_value(tokens[3]) if len(tokens) >= 4 else True
            decorations.setdefault(target, {})[tokens[2]] = value
        elif opcode == "OpEntryPoint" and len(tokens) >= 4:
            model = tokens[1]
            function_id = tokens[2]
            entry_points.append(
                {
                    "name": tokens[3],
                    "stage": SPIRV_STAGE_BY_MODEL.get(model, model),
                    "executionConfig": {},
                    "metadata": {
                        "executionModel": model,
                        "function": function_id,
                    },
                }
            )
        elif opcode == "OpExecutionMode" and len(tokens) >= 3:
            function_id = tokens[1]
            if len(tokens) >= 6 and tokens[2] == "LocalSize":
                execution_modes.setdefault(function_id, {})["local_size"] = [
                    _literal_value(tokens[3]),
                    _literal_value(tokens[4]),
                    _literal_value(tokens[5]),
                ]
        elif (
            opcode == "OpExecutionModeId"
            and len(tokens) >= 6
            and tokens[2] == "LocalSizeId"
        ):
            execution_modes.setdefault(tokens[1], {})["local_size_id"] = tokens[3:6]
        elif (
            opcode in {"OpConstantComposite", "OpSpecConstantComposite"}
            and len(tokens) >= 4
            and tokens[1] == "="
        ):
            composites[tokens[0]] = tokens[4:]
        elif opcode == "OpTypePointer" and len(tokens) >= 5 and tokens[1] == "=":
            pointer_types[tokens[0]] = (tokens[3], tokens[4])
        elif opcode == "OpTypeBool" and len(tokens) >= 3 and tokens[1] == "=":
            scalar_types[tokens[0]] = "bool"
        elif opcode == "OpTypeInt" and len(tokens) >= 5 and tokens[1] == "=":
            width = _int_value(tokens[3])
            signed = _int_value(tokens[4])
            if width == 32:
                scalar_types[tokens[0]] = "int" if signed else "uint"
            elif width is not None:
                scalar_types[tokens[0]] = f"i{width}" if signed else f"u{width}"
        elif opcode == "OpTypeFloat" and len(tokens) >= 4 and tokens[1] == "=":
            width = _int_value(tokens[3])
            scalar_types[tokens[0]] = {
                16: "half",
                32: "float",
                64: "double",
            }.get(width, f"f{width}" if width is not None else "float")
        elif opcode == "OpVariable" and len(tokens) >= 4 and tokens[1] == "=":
            variable_type = tokens[3]
            storage_class = tokens[4] if len(tokens) >= 5 else None
            variables[tokens[0]] = {
                "typeId": variable_type,
                "storageClass": storage_class,
            }
        elif opcode in {"OpSpecConstant", "OpConstant"} and len(tokens) >= 5:
            constants_by_id[tokens[0]] = {
                "kind": (
                    "specialization-constant"
                    if opcode == "OpSpecConstant"
                    else "scalar-constant"
                ),
                "typeId": tokens[3],
                "value": _literal_value(tokens[4]),
            }
        elif (
            opcode in {
                "OpSpecConstantTrue",
                "OpSpecConstantFalse",
                "OpConstantTrue",
                "OpConstantFalse",
            }
            and len(tokens) >= 4
        ):
            constants_by_id[tokens[0]] = {
                "kind": (
                    "specialization-constant"
                    if opcode.startswith("OpSpec")
                    else "scalar-constant"
                ),
                "typeId": tokens[3],
                "value": opcode.endswith("True"),
            }

    diagnostics = _reflect_spirv_workgroup_sizes(
        entry_points,
        execution_modes=execution_modes,
        composites=composites,
        constants=constants_by_id,
        decorations=decorations,
        names=names,
    )

    resources = []
    for variable_id, variable in variables.items():
        decorate = decorations.get(variable_id, {})
        if "BuiltIn" in decorate or (
            "Binding" not in decorate and "DescriptorSet" not in decorate
        ):
            continue
        storage_class = variable.get("storageClass")
        pointee = pointer_types.get(variable.get("typeId"), (storage_class, None))[1]
        pointee_decorate = decorations.get(str(pointee), {})
        resources.append(
            {
                "name": names.get(variable_id, variable_id.lstrip("%")),
                "kind": _spirv_resource_kind(str(storage_class), pointee, decorations),
                "type": names.get(str(pointee), str(pointee) if pointee else None),
                "set": decorate.get("DescriptorSet", 0),
                "binding": decorate.get("Binding"),
                "access": _spirv_resource_access(
                    str(storage_class), decorate, pointee_decorate
                ),
                "metadata": {
                    "id": variable_id,
                    "storageClass": storage_class,
                    "typeId": variable.get("typeId"),
                },
            }
        )
    users = spirv_users(source)
    if users is None:
        resources = _annotate_spirv_resource_entry_points(resources, entry_points)

    constants = []
    specialization_constants = []
    for constant_id, constant in constants_by_id.items():
        decorate = decorations.get(constant_id, {})
        if constant["kind"] == "scalar-constant" and constant_id not in names:
            continue
        source_type = _spirv_type_name(str(constant.get("typeId")), names, scalar_types)
        payload = {
            "name": names.get(constant_id, constant_id.lstrip("%")),
            "kind": constant["kind"],
            "dtype": source_type,
            "required": False,
            "source": (
                "spirv.spec-constant"
                if constant["kind"] == "specialization-constant"
                else "spirv.constant"
            ),
            "metadata": {"id": constant_id, "typeId": constant.get("typeId")},
        }
        if "SpecId" in decorate:
            payload["id"] = decorate["SpecId"]
        if constant["kind"] == "specialization-constant":
            payload.update(
                {
                    "sourceType": source_type,
                    "default": constant.get("value"),
                    "defaultValue": constant.get("value"),
                    "overridden": False,
                    "overrideStatus": "not-overridden",
                    "status": "defaulted",
                }
            )
            specialization_constants.append(payload)
        else:
            payload["value"] = constant.get("value")
            constants.append(payload)

    return _finalize_reflection(
        parser="spirv-reflection",
        artifact_format=artifact_format,
        entry_points=entry_points,
        resources=resources,
        constants=constants,
        specialization_constants=specialization_constants,
        diagnostics=diagnostics,
        users=users,
    )


def _reflect_spirv_workgroup_sizes(
    entry_points: Sequence[dict[str, Any]],
    *,
    execution_modes: Mapping[str, Mapping[str, Any]],
    composites: Mapping[str, Sequence[str]],
    constants: Mapping[str, Mapping[str, Any]],
    decorations: Mapping[str, Mapping[str, Any]],
    names: Mapping[str, str],
) -> list[ReflectionDiagnostic]:
    """Set each entry point's ``executionConfig``; diagnose a size that is not made of constants."""
    diagnostics = []
    builtin = spirv_workgroup_size_builtin(decorations)
    for entry_point in entry_points:
        metadata = entry_point.setdefault("metadata", {})
        try:
            config, size_metadata = spirv_entry_execution_config(
                entry_point,
                mode=execution_modes.get(metadata.get("function")),
                builtin=builtin,
                composites=composites,
                constants=constants,
                decorations=decorations,
                names=names,
            )
        except WorkgroupSizeReflectionError as exc:
            diagnostics.append(
                ReflectionDiagnostic(
                    REFLECTION_INCOMPLETE_OUTPUT,
                    f"Workgroup size of entry point {entry_point.get('name')} "
                    f"is not reflectable: {exc}.",
                    details={
                        "entryPoint": entry_point.get("name"),
                        "reasonKind": "workgroup-size-unresolved",
                    },
                )
            )
            continue
        entry_point["executionConfig"] = config
        metadata.update(size_metadata)
    return diagnostics


def _annotate_spirv_resource_entry_points(
    resources: Sequence[Mapping[str, Any]],
    entry_points: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    annotated = [dict(resource) for resource in resources]
    entry_names = [
        str(entry_point.get("name"))
        for entry_point in entry_points
        if isinstance(entry_point.get("name"), str)
    ]
    if not entry_names:
        return annotated

    for resource in annotated:
        owner = _spirv_resource_entry_point_by_name(resource, entry_names)
        if owner is not None:
            metadata = dict(resource.get("metadata") or {})
            metadata.setdefault("entryPoint", owner)
            resource["metadata"] = metadata

    if len(entry_names) <= 1 or len(annotated) % len(entry_names):
        return annotated

    group_size = len(annotated) // len(entry_names)
    if group_size == 0:
        return annotated
    groups = [
        annotated[index : index + group_size]
        for index in range(0, len(annotated), group_size)
    ]
    first_signature = [
        _spirv_resource_layout_signature(resource) for resource in groups[0]
    ]
    if not all(
        [_spirv_resource_layout_signature(resource) for resource in group]
        == first_signature
        for group in groups[1:]
    ):
        return annotated

    for entry_name, group in zip(entry_names, groups):
        for resource in group:
            metadata = dict(resource.get("metadata") or {})
            metadata.setdefault("entryPoint", entry_name)
            resource["metadata"] = metadata
    return annotated


def _spirv_resource_entry_point_by_name(
    resource: Mapping[str, Any], entry_names: Sequence[str]
) -> str | None:
    metadata = resource.get("metadata")
    metadata_id = metadata.get("id") if isinstance(metadata, Mapping) else ""
    candidates = (
        str(resource.get("type") or ""),
        str(resource.get("name") or ""),
        str(metadata_id or ""),
    )
    for entry_name in entry_names:
        prefixes = (f"{entry_name}_", f"{entry_name}.", f"{entry_name}$")
        if any(candidate.startswith(prefixes) for candidate in candidates):
            return entry_name
    return None


def _spirv_resource_layout_signature(resource: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        resource.get("set", 0),
        resource.get("binding"),
        resource.get("kind"),
        resource.get("name"),
    )


def _spirv_tokens(line: str) -> list[str]:
    stripped = line.split(";", 1)[0].strip()
    if not stripped:
        return []
    try:
        return shlex.split(stripped)
    except ValueError:
        return stripped.split()


def _spirv_opcode(tokens: Sequence[str]) -> str | None:
    if not tokens:
        return None
    if len(tokens) > 2 and tokens[1] == "=":
        return tokens[2]
    return tokens[0]


def _spirv_resource_kind(
    storage_class: str,
    pointee: str | None,
    decorations: Mapping[str, Mapping[str, Any]],
) -> str:
    decorate = decorations.get(str(pointee), {}) if pointee is not None else {}
    if storage_class == "UniformConstant":
        return "texture"
    if storage_class == "Uniform":
        return "buffer" if "BufferBlock" in decorate else "constant-buffer"
    if storage_class == "StorageBuffer":
        return "buffer"
    return "resource"


def _spirv_resource_access(
    storage_class: str,
    decorations: Mapping[str, Any],
    pointee_decorations: Mapping[str, Any],
) -> str | None:
    if "NonReadable" in decorations:
        return "write"
    if "NonWritable" in decorations:
        return "read"
    if storage_class == "Uniform" and "BufferBlock" in pointee_decorations:
        return "read_write"
    if storage_class == "Uniform":
        return "read"
    if storage_class == "StorageBuffer":
        return "read_write"
    return None


def _spirv_type_name(
    type_id: str,
    names: Mapping[str, str],
    scalar_types: Mapping[str, str] | None = None,
) -> str | None:
    if scalar_types is not None and type_id in scalar_types:
        return scalar_types[type_id]
    lowered = type_id.lower()
    if "uint" in lowered:
        return "uint"
    if "int" in lowered:
        return "int"
    if "float" in lowered:
        return "float"
    if "bool" in lowered:
        return "bool"
    return names.get(type_id, type_id.lstrip("%") if type_id else None)


def _literal_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return text
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return parse_c_family_integral_literal(text)
    except CFamilyIntegralLiteralError:
        pass
    if lowered.endswith(("u", "f", "h")):
        text = text[:-1]
    try:
        return int(text, 0)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return value.strip()


def _stage_name(stage: str | None) -> str | None:
    if stage is None:
        return None
    label = str(stage).strip().lower().replace("-", "_")
    if not label:
        return None
    return {
        "vert": "vertex",
        "vs": "vertex",
        "frag": "fragment",
        "fs": "fragment",
        "pixel": "fragment",
        "ps": "fragment",
        "comp": "compute",
        "cs": "compute",
        "geom": "geometry",
        "gs": "geometry",
        "tesc": "tessellation_control",
        "tese": "tessellation_evaluation",
    }.get(label, label)


__all__ = [
    "REFLECTION_AMBIGUOUS_BINDING",
    "REFLECTION_EMPTY",
    "REFLECTION_INCOMPLETE_OUTPUT",
    "REFLECTION_PARSE_FAILED",
    "REFLECTION_TOOL_UNAVAILABLE",
    "REFLECTION_UNSUPPORTED_FORMAT",
    "ReflectionDiagnostic",
    "empty_host_interface_record",
    "host_interface_record",
    "reflect_target_host_interface",
]
