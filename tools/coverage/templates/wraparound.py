"""A lossless projection of three unsigned words through four exact float32 integers."""

from .base import Template

# The first output retains the original sum and top nibbles for n in [0, 15].
# Capture the other 84 bits independently, even when two operations change.
_FIELDS = (
    "(b & 15u) | ((c >> 28u) << 4u) | ((d >> 28u) << 8u) | ((b & 65520u) << 8u)",
    "c & 16777215u",
    "d & 16777215u",
    "(b >> 16u) | (((c >> 24u) & 15u) << 16u) | (((d >> 24u) & 15u) << 20u)",
)


def probe(language=""):
    body = (
        "uint a = 4294967295u;\nuint n = uint(iin[i]);\nuint b = a + n + 1u;\nuint c = n * 2654435761u;\n"
        "uint d = n - 16u;"
    )
    cast = "float({})"
    if language in ("cuda", "opencl"):
        body = body.replace("uint(iin[i])", "(uint)iin[i]")
        if language == "cuda":
            body = body.replace("uint", "unsigned int")
        cast = "(float)({})"
    elif language == "wgsl":
        body = body.replace("uint ", "let ").replace("uint(", "u32(")
        cast = "f32({})"
    elif language == "rust":
        body = (
            "let a: u32 = 4294967295;\nlet n = iin[i] as u32;\nlet b = a.wrapping_add(n).wrapping_add(1);\n"
            "let c = n.wrapping_mul(2654435761);\nlet d = n.wrapping_sub(16);"
        )
        cast = "({}) as f32"
    elif language == "mojo":
        body = (
            "var a: UInt32 = 4294967295\nvar n = UInt32(iin[i])\nvar b = a + n + 1\nvar c = n * 2654435761\n"
            "var d = n - 16"
        )
        cast = "Float32({})"

    suffix = "" if language in ("rust", "mojo") else "u"
    for i, field in enumerate(_FIELDS):
        if i and language == "webgl":
            # The fragment wrapper projects these locals into the other channels.
            target = f"float witness{i}"
        else:
            target = f"outp[i + {64 * i}{suffix}]" if i else "outp[i]"
        value = cast.format(field if suffix else field.replace("u", ""))
        body += f"\n{target} = {value}" + ("" if language == "mojo" else ";")
    return Template(body)
