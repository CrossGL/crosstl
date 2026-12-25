"""The record that tells a host which generated buffers hold the size of another buffer.

A Metal buffer argument has no size a shader can ask for, so a program that reads one takes it from a buffer the host
fills (:mod:`.codegen.metal_buffer_sizes`). The artifact's leading ``// crosstl-buffer-sizes:`` line names each such
buffer, the buffer it measures and the unit of its ``uint`` values, ``bytes`` or ``elements``::

    // crosstl-buffer-sizes: {"resources":{"itemsSize":{"buffer":"items","unit":"bytes"}},"schemaVersion":1}
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from .artifact_contracts import BUFFER_SIZE_PREFIX, artifact_contract_headers
from .refusals import MetadataContractError

__all__ = ["apply_buffer_sizes", "buffer_size_header", "parse_buffer_size_header"]

UNITS = frozenset({"bytes", "elements"})
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise MetadataContractError(f"Duplicate buffer size key {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise MetadataContractError(f"Non-finite buffer size value {value!r}.")


def _validated(resources: Any) -> dict[str, dict[str, str]]:
    if not isinstance(resources, Mapping) or not resources:
        raise MetadataContractError("Buffer sizes require at least one resource.")
    result = {}
    for name, record in resources.items():
        if (
            not isinstance(record, Mapping)
            or set(record) != {"buffer", "unit"}
            or record["unit"] not in UNITS
            or not all(
                isinstance(item, str) and _NAME.fullmatch(item)
                for item in (name, record["buffer"])
            )
        ):
            raise MetadataContractError(f"Invalid buffer size record for {name!r}.")
        result[name] = dict(record)
    return result


def buffer_size_header(resources: Mapping[str, Mapping[str, str]]) -> str:
    """Serialize the record for the leading artifact contract block."""
    payload = {"schemaVersion": 1, "resources": _validated(resources)}
    return (
        BUFFER_SIZE_PREFIX
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    )


def parse_buffer_size_header(source: str) -> dict[str, dict[str, str]]:
    """Read the record of ``source``, or an empty one."""
    line = artifact_contract_headers(source).get(BUFFER_SIZE_PREFIX)
    if line is None:
        return {}
    try:
        payload = json.loads(
            line[len(BUFFER_SIZE_PREFIX) :],
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise MetadataContractError(f"Invalid buffer size JSON: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schemaVersion", "resources"}
        or type(payload["schemaVersion"]) is not int
        or payload["schemaVersion"] != 1
    ):
        raise MetadataContractError("Unsupported buffer size header schema.")
    return _validated(payload["resources"])


def apply_buffer_sizes(
    resources: list[dict[str, Any]], records: Mapping[str, Mapping[str, str]]
) -> None:
    """Attach each record to the reflected resources of its name, one for each entry point that takes the buffer."""
    pending = []
    for name, record in records.items():
        matches = [
            resource
            for resource in resources
            if re.fullmatch(rf"{name}(?:_\d+)?", str(resource.get("name")))
        ]
        if not matches or any(
            match.get("access") != "read"
            or match.get("kind") not in {"buffer", "constant-buffer"}
            for match in matches
        ):
            raise MetadataContractError(
                f"Buffer size resource {name!r} is missing or writable."
            )
        pending.extend((match, record) for match in matches)
    for resource, record in pending:
        resource.setdefault("metadata", {})["bufferSize"] = dict(record)
