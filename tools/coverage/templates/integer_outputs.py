"""Integer operations observed through four exact binary32 values."""

from .base import Template

# The first output retains the original sum and top nibbles for n in [0, 15].
# Capture the other 84 bits independently, even when two operations change.
_FIELDS = (
    "(b & 15u) | ((c >> 28u) << 4u) | ((d >> 28u) << 8u) | ((b & 65520u) << 8u)",
    "c & 16777215u",
    "d & 16777215u",
    "(b >> 16u) | (((c >> 24u) & 15u) << 16u) | (((d >> 24u) & 15u) << 20u)",
)


def wraparound(language=""):
    body = (
        "uint a = 4294967295u;\nuint n = uint(iin[i]);\nuint b = a + n + 1u;\nuint c = n * 2654435761u;\n"
        "uint d = n - 16u;"
    )
    if language in ("cuda", "opencl"):
        body = body.replace("uint(iin[i])", "(uint)iin[i]")
        if language == "cuda":
            body = body.replace("uint", "unsigned int")
    elif language == "wgsl":
        body = body.replace("uint ", "let ").replace("uint(", "u32(")
    elif language == "rust":
        body = (
            "let a: u32 = 4294967295;\nlet n = iin[i] as u32;\nlet b = a.wrapping_add(n).wrapping_add(1);\n"
            "let c = n.wrapping_mul(2654435761);\nlet d = n.wrapping_sub(16);"
        )
    elif language == "mojo":
        body = (
            "var a: UInt32 = 4294967295\nvar n = UInt32(iin[i])\nvar b = a + n + 1\nvar c = n * 2654435761\n"
            "var d = n - 16"
        )

    fields = _FIELDS
    if language in ("rust", "mojo"):
        fields = tuple(field.replace("u", "") for field in fields)
    return _outputs(language, body, fields)


def bitwise(language=""):
    body = (
        "int a = iin[i];\nint masked = a & 6;\nint flipped = a ^ 5;\n"
        "int combined = masked | flipped;\nint inverted = ~a;"
    )
    if language in ("wgsl", "rust"):
        body = body.replace("int ", "let ")
        if language == "rust":
            body = body.replace("~a", "!a")
    elif language == "mojo":
        body = body.replace("int ", "var ").replace(";", "")
    # Preserve the original sum, then observe all intermediates needed to
    # recover each operation independently, including the complement.
    return _outputs(
        language, body, ("combined + inverted", "masked", "flipped", "combined")
    )


def negation(body, language=""):
    # Keep the original checksum, including d == b. The three extra words
    # reveal all of b and c even if b and d are corrupted identically.
    fields = ("b & 16777215u", "c & 16777215u", "(b >> 24u) | ((c >> 24u) << 8u)")
    if language in ("rust", "mojo"):
        fields = tuple(field.replace("u", "") for field in fields)
    return _outputs(language, body, fields, start=1)


def unsigned_float(language="", body=None):
    if body is None:
        body = (
            "uint k = uint(iin[i] & 15);\nfloat big = float(k) * 268435456.0;\nuint u = uint(big);\n"
            "uint v = u + 2147483648u;\nfloat back = float(v);\n"
            "outp[i] = float(u >> 24u) + float(v >> 28u) * 512.0 + float(uint(float(k) * 2.75)) * 8192.0"
            " + (back >= 2147483648.0 ? 524288.0 : 0.0);"
        )
    # The summary keeps the top byte of u and the top nibble of v.
    # Their remaining bits must be zero. Even when a bad 28-bit residue
    # rounds in binary32, no nonzero residue can round to zero.
    suffix = "" if language in ("rust", "mojo") else "u"
    fields = (f"u & 16777215{suffix}", f"v & 268435455{suffix}", "back")
    return _outputs(language, body, fields, start=1)


def _outputs(language, body, fields, start=0):
    cast = {
        "opencl": "(float)({})",
        "cuda": "(float)({})",
        "wgsl": "f32({})",
        "rust": "({}) as f32",
        "mojo": "Float32({})",
    }.get(language, "float({})")
    suffix = "" if language in ("rust", "mojo") else "u"
    for i, field in enumerate(fields, start):
        if i and language == "webgl":
            # The fragment wrapper projects these locals into the other channels.
            target = f"float witness{i}"
        else:
            target = f"outp[i + {64 * i}{suffix}]" if i else "outp[i]"
        value = cast.format(field)
        body += f"\n{target} = {value}" + ("" if language == "mojo" else ";")
    return Template(body)
