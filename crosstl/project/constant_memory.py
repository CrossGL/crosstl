"""Match initialized CUDA and HIP symbols to reflected project buffers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager

from crosstl.translator.codegen.scalar_constant_folding import round_to_binary32
from crosstl.translator.semantics.constant_memory import TARGETS, recording_defaults

DEFAULTS = "constantMemoryDefaults"
_METADATA = "constantMemoryDefault"
_WGSL_TYPES = {"float32": "f32", "int32": "i32", "uint32": "u32"}


@contextmanager
def record(provenance):
    """Capture defaults before the project splits a module into entry artifacts."""
    if provenance is None:
        yield
        return
    with recording_defaults() as records:
        yield
    if records:
        provenance[DEFAULTS] = records


def _valid(record):
    if not isinstance(record, dict) or set(record) - {"blockName"} != {
        "name",
        "set",
        "binding",
        "dtype",
        "value",
    }:
        return False
    if not isinstance(record["name"], str) or not record["name"].isidentifier():
        return False
    if "blockName" in record and not (
        isinstance(record["blockName"], str) and record["blockName"].isidentifier()
    ):
        return False
    if (
        type(record["set"]) is not int
        or record["set"] != 0
        or type(record["binding"]) is not int
        or record["binding"] < 0
    ):
        return False
    dtype, value = record["dtype"], record["value"]
    if dtype == "float32":
        return (
            type(value) is float
            and math.isfinite(value)
            and round_to_binary32(value) == value
        )
    return type(value) is int and (
        dtype == "int32"
        and -(2**31) <= value < 2**31
        or dtype == "uint32"
        and 0 <= value < 2**32
    )


def defaults(artifact):
    """Index the original source's typed, unambiguous initializer records by slot."""
    provenance = artifact.get("provenance")
    records = provenance.get(DEFAULTS) if isinstance(provenance, Mapping) else None
    if (
        not isinstance(records, list)
        or not records
        or artifact.get("sourceBackend") not in ("cuda", "hip")
        or artifact.get("target") not in TARGETS
        or not all(map(_valid, records))
        or len({r["binding"] for r in records}) != len(records)
        or len({r["name"] for r in records}) != len(records)
    ):
        return {}
    return {r["binding"]: r for r in records}


def _matches(record, target, resource):
    """Require a read-only scalar at the original slot, with the expected name."""
    symbol = record["name"]
    if (
        type(resource.get("set")) is not int
        or resource["set"] != record["set"]
        or type(resource.get("binding")) is not int
        or resource["binding"] != record["binding"]
        or resource.get("access") != "read"
    ):
        return False
    if target == "wgsl":
        return (
            resource.get("kind") == "uniform"
            and resource.get("name") == symbol
            and resource.get("type") == _WGSL_TYPES[record["dtype"]]
        )
    if resource.get("kind") != "constant-buffer":
        return False
    block = record.get("blockName", symbol + "_block")
    if target == "metal":
        return (
            resource.get("name") == block[0].lower() + block[1:]
            and resource.get("type") == f"constant {block}&"
        )
    if resource.get("name") != block or resource.get("type") != block:
        return False
    if target == "vulkan":
        return True
    layout = resource.get("scalarLayout") or resource.get("metadata", {}).get(
        "scalarLayout"
    )
    return (
        isinstance(layout, Mapping)
        and layout.get("memberName") == symbol
        and layout.get("elementType") == record["dtype"]
        and layout.get("memberOffsetBytes") == 0
        and layout.get("elementSizeBytes") == 4
    )


def attach(artifact, resources):
    """Expose defaults in both artifact and binding manifests."""
    by_slot = defaults(artifact)
    if not by_slot:
        return
    for resource in resources:
        slot = resource.get("binding")
        if type(slot) is not int:
            continue
        record = by_slot.get(slot)
        if record and _matches(record, artifact["target"], resource):
            resource.setdefault("metadata", {})[_METADATA] = dict(record)


def for_binding(by_slot, target, binding):
    """Do not infer a default from a fixture's metadata or a moved slot."""
    if not by_slot or type(binding.binding) is not int:
        return None
    marker = binding.metadata.get(_METADATA)
    record = by_slot.get(binding.binding)
    if (
        _valid(marker)
        and record == marker
        and _matches(record, target, binding.to_json())
    ):
        return record
    return None
