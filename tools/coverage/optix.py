"""Slang's multilevel traversal queries, checked by compiling closest-hit programs to OptiX PTX."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .dialect import Dialect, ProbeError
from .model import Feature, Param, Signature, Type

INCLUDE = "CROSSTL_COVERAGE_OPTIX_INCLUDE"
_HANDLE = Type("uint64")
_INDEX = Type("uint")
_TRANSFORM = Type("float", (4, 3))
_KIND = Type.other("TRAVERSABLE_TRANSFORM_TYPE")


def _signature(result: Type, *args: Type) -> Signature:
    return Signature(result, tuple(Param(arg) for arg in args))


# hlsl.meta.slang declarations and the corresponding OptiX device operations.
_QUERIES = {
    "GetInstanceTraversable": (
        _signature(_HANDLE, _HANDLE, _INDEX),
        "instance_traversable_from_ias",
    ),
    "GetTraversableChild": (_signature(_HANDLE, _HANDLE), "instance_child_from_handle"),
    "GetTraversableInstanceId": (
        _signature(_INDEX, _HANDLE),
        "instance_id_from_handle",
    ),
    "GetTraversableObjectToWorld": (
        _signature(_TRANSFORM, _HANDLE),
        "instance_transform_from_handle",
    ),
    "GetTraversableWorldToObject": (
        _signature(_TRANSFORM, _HANDLE),
        "instance_inverse_transform_from_handle",
    ),
    "GetTraversableTransformType": (
        _signature(_KIND, _HANDLE),
        "transform_type_from_handle",
    ),
    "GetTransformListHandle": (_signature(_HANDLE, _INDEX), "transform_list_handle"),
    "GetTransformListSize": (_signature(_INDEX), "transform_list_size"),
}


def is_query(name: str) -> bool:
    """Whether the function uses the separate OptiX traversal profile."""
    return name in _QUERIES


def matches(name: str, signature: Signature | None) -> bool:
    return is_query(name) and _QUERIES[name][0] == signature


def probe(feature: Feature, dialect: Dialect) -> str:
    """Preserve 64-bit handles and every row of each transform, including translation components."""
    sig = feature.signature
    if (
        dialect.language not in ("slang", "crossgl")
        or feature.stage != "closest-hit"
        or not matches(feature.name, sig)
    ):
        raise ProbeError("no OptiX probe for this signature or stage")
    buffers, args = [], []
    for param in sig.params:
        kind, name = (
            ("uint64_t", "handles") if param.type == _HANDLE else ("uint", "indices")
        )
        buffers.append((kind, name))
        args.append(f"{name}[i]")
    call = f"{feature.name}({', '.join(args)})"
    if sig.result == _TRANSFORM:
        crossgl = dialect.language == "crossgl"
        buffers.append(("vec4" if crossgl else "float4", "outp"))
        matrix = "mat4x3" if crossgl else "float3x4"
        rows = "transpose(transform)" if crossgl else "transform"
        body = [f"{matrix} transform = {call};"]
        body.extend(f"outp[{i}] = {rows}[{i}];" for i in range(3))
    else:
        buffers.append(("uint64_t" if sig.result == _HANDLE else "uint", "outp"))
        if sig.result == _KIND:
            body = [f"{_KIND.opaque} kind = {call};", "outp[0] = uint(kind);"]
        else:
            body = [f"outp[0] = {call};"]
    return dialect.raytracing(feature.stage, buffers, body)


def include() -> Path | None:
    value = os.environ.get(INCLUDE)
    if value:
        path = Path(value).expanduser().resolve()
        if all((path / header).is_file() for header in ("optix.h", "optix_device.h")):
            return path
    return None


def fingerprint() -> str:
    """Include SDK headers in cached verdicts, even when the user upgrades them in place."""
    root = include()
    digest = hashlib.sha256()
    if root:
        for directory in (root, root / "internal"):
            for path in sorted(directory.glob("optix*.h")):
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def query(source: str) -> str:
    names = [name for name in _QUERIES if re.search(rf"\b{name}\s*\(", source)]
    return names[0] if len(names) == 1 else ""


def ptx_error(source: str, ptx: str) -> str:
    """A successful launch of the compiler alone does not guarantee the entry or operation survived."""
    name = query(source)
    if not name:
        return "expected one OptiX traversal query"
    signature, operation = _QUERIES[name]
    ptx = re.sub(r"//[^\n]*|/\*.*?\*/", "", ptx, flags=re.DOTALL)
    entry = re.search(r"\.entry\s+__closesthit__\w+", ptx)
    if not entry:
        return "no OptiX closest-hit entry in PTX"
    ptx = re.split(r"\.(?:entry|func)\b", ptx[entry.end() :], maxsplit=1)[0]
    if not re.search(rf"\bcall\b[^;]*\b_optix_get_{operation}\b", ptx):
        return f"PTX is missing the {name} operation"
    loads = re.findall(r"\bld\.global(?:\.nc)?\.[bus](32|64)\b", ptx)
    expected = ["64" if param.type == _HANDLE else "32" for param in signature.params]
    if sorted(loads) != sorted(expected):
        return f"PTX does not load the {name} arguments at their declared widths"
    # nvcc can scalarize the vector stores. Check their total width.
    stores = re.findall(r"\bst\.global(?:\.v([24]))?\.[bufs](32|64)\b", ptx)
    required = {_HANDLE: 64, _TRANSFORM: 3 * 4 * 32}.get(signature.result, 32)
    if sum(int(lanes or 1) * int(bits) for lanes, bits in stores) != required:
        return f"PTX does not store the full {name} result"
    return ""
