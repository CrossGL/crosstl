"""Observe cross-invocation writes before and after Rust's synchronizing barriers."""

from __future__ import annotations

from . import execution
from .dialect import Dialect
from .model import Type


def kernel(
    method: str, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]]:
    """Read another invocation's words after the barrier. The baseline reads only its own."""
    count = execution.THREADS
    rust = dialect.language == "rust"
    suffix = "" if rust else "u"
    shared = method != "device_memory_barrier_with_group_sync"
    storage = method != "workgroup_memory_barrier_with_group_sync"
    word = Type("uint")
    buffers = [(dialect.type(word), key) for key in ("uin", "outp")]
    declarations = []
    index = "i as u32" if rust else "i"
    # The fixture supplies 0..15. Include the lane so duplicate words still identify their writer.
    value = f"{dialect.read('uin', 0)} + ({index}) * 16{suffix}"
    body = [dialect.declare(word, "value", value)]
    if storage:
        body.append("outp[i] = value;")
    if shared:
        declarations.append(
            f"#[spirv(workgroup)] tile: &mut [u32; {count}]"
            if rust
            else dialect.workgroup(Type("uint", count=count), "tile")
        )
        body.append(f"tile[i] = value ^ 1{suffix};")
    if not baseline:
        body.append(dialect.statement(dialect.call(name, [])))
    step = count if baseline else count // 2
    peer = f"(i + {step}{suffix}) % {count}{suffix}"
    if storage:
        body.append(f"outp[i + {count}{suffix}] = outp[{peer}];")
    if shared:
        target = f"i + {2*count}{suffix}" if storage else "i"
        body.append(f"outp[{target}] = tile[{peer}];")
    source = dialect.kernel(buffers, body, declarations=declarations, lanes=count)
    # The storage exchange keeps both the original word and the peer copy.
    outputs = (2 if storage else 0) + int(shared)
    return source, ("uint",) + (f"-> {word!r}",) * outputs
