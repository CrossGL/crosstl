"""A linked existential value for Slang's createDynamicObject<T, U> intrinsic."""

from __future__ import annotations

from .model import Param, Signature, Type

INTERFACE = "IProbeDynamicValue"
PAYLOAD = "ProbeDynamicPayload"
CALL = f"createDynamicObject<{INTERFACE}, {PAYLOAD}>"
SIGNATURE = Signature(
    Type.other(INTERFACE), (Param(Type("uint"), "const"), Param(Type.other(PAYLOAD)))
)


def kernel(dialect, baseline):
    """Read a different value per invocation. The baseline calls the same method directly."""
    native = dialect.language == "slang"
    interface = (
        f"interface {INTERFACE} {{ int readValue(); }}"
        if native
        else f"trait {INTERFACE} {{ fn readValue(self) -> int; }}"
    )
    base = f" : {INTERFACE}" if native else ""
    prelude = [
        interface,
        f"struct {PAYLOAD}{base} {{",
        "    int payload;",
        "    int readValue() { return payload ^ 13; }",
        "}",
    ]
    body = [f"{PAYLOAD} data;", "data.payload = iin[i];"]
    if not baseline:
        body.append(f"{INTERFACE} object = {CALL}(0u, data);")
    receiver = "data" if baseline else "object"
    body.append(f"outp[i] = {receiver}.readValue();")
    return dialect.kernel([("int", "iin"), ("int", "outp")], body, prelude=prelude)
