"""Rotation probes for glam 0.34.1, using the same intrinsic XYZ order as the Rust dialect."""

from .dialect import Dialect, ProbeError
from .model import Feature, Param, Signature, Type

# Columns of Rx * Ry * Rz. The four-component quaternion uses half angles and glam's sign convention
# for the middle angle, so the sign of the y component is preserved even at zero.
_MATRIX = (
    "mat4("
    "vec4(c.y * c.z, s.y * (s.x * c.z) + c.x * s.z, -s.y * (c.x * c.z) + s.x * s.z, 0.0), "
    "vec4(-c.y * s.z, -s.y * (s.x * s.z) + c.x * c.z, s.y * (c.x * s.z) + s.x * c.z, 0.0), "
    "vec4(s.y, -c.y * s.x, c.y * c.x, 0.0), vec4(0.0, 0.0, 0.0, 1.0))"
)
_QUATERNION = (
    "vec4(c.y * (s.x * c.z) - s.y * (c.x * s.z), -(c.y * (s.x * s.z) + s.y * (c.x * c.z)), "
    "c.y * (c.x * s.z) - s.y * (s.x * c.z), c.y * (c.x * c.z) + s.y * (s.x * s.z))"
)
_AXIS_ANGLE = "(len >= 0.00000001 ? vec4(q.xyz / len, 2.0 * atan(len, q.w)) : vec4(1.0, 0.0, 0.0, 0.0))"
EXPRESSIONS = {
    "Mat4::from_euler": _MATRIX,
    "Quat::from_euler": _QUATERNION,
    "Quat::to_axis_angle": _AXIS_ANGLE,
}
_VEC4 = Type("float", (4,))


def counterpart(name: str) -> Signature:
    if name == "Quat::to_axis_angle":
        return Signature(_VEC4, (Param(_VEC4),))
    value = Type("float", (4, 4)) if name == "Mat4::from_euler" else _VEC4
    return Signature(value, (Param(Type("float")),) * 3)


def inputs(name: str, data, count: int):
    """Use signed rotations, exact identity, a quarter turn and both sides of glam's tiny-axis cutoff."""
    import numpy as np

    if name.endswith("::from_euler"):
        data[:9] = [0, 0, 0, np.pi / 2, 0, 0, -np.pi / 2, 0, np.pi / 3]
        return data
    # A sliding window of random floats is not a unit quaternion. Give each invocation its own four words.
    q = np.random.default_rng(0).normal(size=(count, 4))
    cases = [
        (0, 0, 0, 1),
        (0, 0, 0, -1),
        (0, 1, 0, 1),
        (0, -1, 0, 1),
        (1, 0, 0, 0),
        (1, 2, 3, 4),
        (-1, -2, -3, -4),
        (0, 1e-9, 0, 1),
        (0, 1e-7, 0, 1),
    ]
    q[: len(cases)] = cases
    q /= np.linalg.norm(q, axis=1)[:, None]
    return q.astype(np.float32).ravel()


def kernel(
    feature: Feature, dialect: Dialect, baseline: bool
) -> tuple[str, tuple[str, ...]]:
    """Store all four matrix columns or all four result components, including the angle of the tuple."""
    if dialect.language not in ("rust", "crossgl") or feature.stage != "compute":
        raise ProbeError("glam rotations need a Rust or CrossGL compute kernel")
    rust = dialect.language == "rust"
    buffers = [(dialect.type(Type("float")), "fin"), (dialect.type(_VEC4), "outp")]
    if feature.name == "Quat::to_axis_angle":
        count = 4
        args = ", ".join(f"fin[i * 4 + {k}]" for k in range(4))
        body = _axis_angle(rust, args, feature.crossgl, baseline)
    else:
        count = 3
        body = _from_euler(rust, feature, baseline)
    reads = (*(("float",) * count), f"-> {_VEC4!r}")
    return dialect.kernel(buffers, body), reads


def _axis_angle(rust: bool, args: str, expression: str, baseline: bool) -> list[str]:
    if rust:
        lines = [f"let q = Vec4::new({args});"]
        if not baseline:
            return [
                *lines,
                "let (axis, angle) = Quat::from_vec4(q).to_axis_angle();",
                "outp[i] = axis.extend(angle);",
            ]
    else:
        lines = [f"vec4 q = vec4({args});"]
        if not baseline:
            return [*lines, "float len = length(q.xyz);", f"outp[i] = {expression};"]
    return [*lines, "outp[i] = q;"]


def _from_euler(rust: bool, feature: Feature, baseline: bool) -> list[str]:
    matrix = feature.name == "Mat4::from_euler"
    args = "fin[i], fin[i + 1], fin[i + 2]"
    if baseline:
        vector = "Vec4::new" if rust else "vec4"
        return [f"outp[i] = {vector}({args}, 0.0);"]
    if rust:
        call = f"{feature.spelling}(EulerRot::XYZ, {args})"
        if not matrix:
            return [f"outp[i] = Vec4::from({call});"]
        return [f"let r = {call};"] + [
            f"outp[i * 4 + {k}] = r.{axis}_axis;" for k, axis in enumerate("xyzw")
        ]
    angles = (
        f"vec3({args})" if matrix else "vec3(fin[i], -fin[i + 1], fin[i + 2]) * 0.5"
    )
    lines = [
        f"vec3 angles = {angles};",
        "vec3 s = sin(angles);",
        "vec3 c = cos(angles);",
    ]
    if not matrix:
        return [*lines, f"outp[i] = {feature.crossgl};"]
    return [*lines, f"mat4 r = {feature.crossgl};"] + [
        f"outp[i * 4u + {k}u] = r[{k}];" for k in range(4)
    ]
