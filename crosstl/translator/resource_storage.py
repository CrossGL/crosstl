"""Explicit logical encodings for physically distinct shader buffer storage."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, NoReturn, Sequence

from .artifact_contracts import (
    MAX_ARTIFACT_CONTRACT_HEADER_BYTES,
    RESOURCE_STORAGE_PREFIX,
    artifact_contract_headers,
)
from .refusals import MetadataContractError

MAX_RESOURCE_STORAGE_HEADER_BYTES = MAX_ARTIFACT_CONTRACT_HEADER_BYTES
BINARY16_STORAGE = {
    "logicalElementType": "float16",
    "encoding": "ieee754-binary16",
}


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise MetadataContractError(f"Duplicate resource storage key {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise MetadataContractError(f"Non-finite resource storage value {value!r}.")


def _validated_resources(value: Any) -> dict[str, dict[str, str]]:
    # The header byte limit bounds the record count: one record takes at least 66
    # bytes, so no separate count limit is needed. A module with many entry points,
    # such as a library of template instantiations, can declare hundreds of records.
    if not isinstance(value, Mapping) or not value:
        raise MetadataContractError("Resource storage requires at least one resource.")
    result = {}
    for name, encoding in value.items():
        if (
            not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII) is None
        ):
            raise MetadataContractError(
                "Resource storage names must be source identifiers."
            )
        if not isinstance(encoding, Mapping) or dict(encoding) != BINARY16_STORAGE:
            raise MetadataContractError(
                f"Unsupported logical storage encoding for {name!r}."
            )
        result[name] = dict(encoding)
    return result


def resource_storage_header(resources: Mapping[str, Mapping[str, str]]) -> str:
    """Serialize a source contract for the leading artifact contract block."""
    payload = {"schemaVersion": 1, "resources": _validated_resources(resources)}
    header = RESOURCE_STORAGE_PREFIX + json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    if len(header.encode("utf-8")) > MAX_RESOURCE_STORAGE_HEADER_BYTES:
        raise MetadataContractError("Resource storage header exceeds the byte limit.")
    return header + "\n"


def parse_resource_storage_header(source: str) -> dict[str, dict[str, str]]:
    """Read the leading storage contract, rejecting misplaced declarations."""
    first_line = artifact_contract_headers(source).get(RESOURCE_STORAGE_PREFIX)
    if first_line is None:
        return {}
    if len(first_line.encode("utf-8")) > MAX_RESOURCE_STORAGE_HEADER_BYTES:
        raise MetadataContractError("Resource storage header exceeds the byte limit.")
    try:
        payload = json.loads(
            first_line[len(RESOURCE_STORAGE_PREFIX) :],
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise MetadataContractError(f"Invalid resource storage JSON: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schemaVersion", "resources"}
        or type(payload["schemaVersion"]) is not int
        or payload["schemaVersion"] != 1
    ):
        raise MetadataContractError("Unsupported resource storage header schema.")
    return _validated_resources(payload["resources"])


def encoded_storage_dtype(
    layout: Mapping[str, Any], *, target: str, resource_kind: str, logical_dtype: str
) -> str:
    """Validate a codec and return its physical dtype, without changing bytes."""
    if "storageEncoding" not in layout:
        return logical_dtype
    encoding = layout["storageEncoding"]
    if (
        not isinstance(encoding, Mapping)
        or dict(encoding) != BINARY16_STORAGE
        or logical_dtype != "float16"
        or target != "directx"
        or layout.get("elementType") != "uint16"
        or not (
            (
                resource_kind == "buffer"
                and layout.get("storageLayout") == "hlsl-structured-buffer"
                and layout.get("runtimeSized") is True
            )
            or (
                resource_kind == "constant-buffer"
                and layout.get("storageLayout") == "hlsl-constant-buffer"
                and layout.get("runtimeSized") is False
            )
        )
    ):
        raise MetadataContractError(
            "Binary16 bit storage requires a logical float16 buffer with native "
            "DirectX uint16 structured or constant storage."
        )
    return "uint16"


def apply_resource_storage(
    resources: list[dict[str, Any]], contracts: Mapping[str, Mapping[str, str]]
) -> None:
    """Attach only contracts whose physical layouts were independently reflected."""
    pending = []
    for name, encoding in contracts.items():
        matches = [resource for resource in resources if resource.get("name") == name]
        if len(matches) != 1:
            raise MetadataContractError(
                f"Resource storage name {name!r} is missing or ambiguous."
            )
        resource = matches[0]
        layout = resource.get("scalarLayout")
        if not isinstance(layout, Mapping):
            raise MetadataContractError(
                f"Resource storage for {name!r} has no concrete layout."
            )
        encoded = {**layout, "storageEncoding": dict(encoding)}
        encoded_storage_dtype(
            encoded,
            target="directx",
            resource_kind=resource["kind"],
            logical_dtype=encoding["logicalElementType"],
        )
        pending.append((resource, encoded))
    for resource, encoded in pending:
        resource["scalarLayout"] = encoded
