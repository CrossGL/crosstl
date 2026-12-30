"""The record that tells a host which number stands for which function in a table of functions.

Outside Metal a ``visible_function_table`` is a buffer of ``uint`` that the host fills
(:mod:`.semantics.function_tables`). The artifact's leading ``// crosstl-function-tables:`` line names each such buffer
as the source does, the entry point that takes it and the functions that fit it. The number of a function is its place
in that list, from 1 on, and 0 stands for none::

    // crosstl-function-tables: {"schemaVersion":1,"tables":[{"entryPoint":"k","functions":["flat","round"],"name":"t"}]}

SPIR-V assembly and Mojo have the line behind their own comment sign.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .artifact_contracts import (
    FUNCTION_TABLE_PREFIX,
    artifact_contract_headers,
    with_artifact_contract_header,
)
from .refusals import MetadataContractError

__all__ = ["parse_function_table_header", "with_function_table_header"]

_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_OTHER_COMMENTS = {"mojo": "#", "vulkan": ";"}
_OTHER_LINE = re.compile(rf"\A[#;](?={re.escape(FUNCTION_TABLE_PREFIX[2:])})")


def _is_record(record: Any) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("functions"), list):
        return False
    names = [value for key, value in record.items() if key != "functions"]
    return set(record) - {"entryPoint"} == {"functions", "name"} and all(
        isinstance(name, str) and _NAME.fullmatch(name)
        for name in (*names, *record["functions"])
    )


def _validated(tables: Any) -> list[dict[str, Any]]:
    if not isinstance(tables, list) or not tables:
        raise MetadataContractError("Function tables require at least one record.")
    for record in tables:
        if not _is_record(record):
            raise MetadataContractError(f"Invalid function table record {record!r}.")
    return tables


def with_function_table_header(code: str, program, target, entry_point=None) -> str:
    """Lead ``code``, generated from ``program``, with the record of the tables that ``entry_point`` or all entries take."""
    records = [
        record
        for record in program.annotations.get("function_tables") or ()
        if entry_point is None or record.get("entryPoint") in (None, entry_point)
    ]
    if not records:
        return code
    payload = {"schemaVersion": 1, "tables": _validated(records)}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    header = f"{FUNCTION_TABLE_PREFIX}{text}\n"
    comment = _OTHER_COMMENTS.get(str(target or "").lower())
    if comment is not None:
        return comment + header[len("//") :] + code
    return with_artifact_contract_header(code, header)


def parse_function_table_header(source: str) -> list[dict[str, Any]]:
    """The records of ``source``."""
    source = _OTHER_LINE.sub("//", source)
    line = artifact_contract_headers(source).get(FUNCTION_TABLE_PREFIX)
    if line is None:
        return []
    try:
        payload = json.loads(line[len(FUNCTION_TABLE_PREFIX) :])
    except (ValueError, RecursionError) as exc:
        raise MetadataContractError(f"Invalid function table JSON: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schemaVersion", "tables"}
        or payload["schemaVersion"] != 1
    ):
        raise MetadataContractError("Unsupported function table header schema.")
    return _validated(payload["tables"])
