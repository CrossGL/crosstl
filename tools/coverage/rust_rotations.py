"""Rotation probes for glam 0.34.1, using the same intrinsic XYZ order as the Rust dialect."""

from . import rustgpu
from .dialect import Dialect, ProbeError
from .model import Feature, Param, Signature, Type
from .rust_spellings import rotation_columns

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
# In the singular case glam fixes the third angle to zero before negating all three XYZ angles.
_XYZ = (
    "vec4(regular ? -atan(m[2].y, m[2].z) : -atan(-m[1].z, m[1].y), "
    "-atan(-m[2].x, cy), regular ? -atan(m[1].x, m[0].x) : -0.0, 0.0)"
)
BASIS = "Vec3::any_orthonormal_pair"
DECOMPOSE = "Mat4::to_scale_rotation_translation"
EXPRESSIONS = {
    BASIS: (
        "mat2x3(vec3(1.0 + side * n.x * n.x * a, side * b, -side * n.x), "
        "vec3(b, side + n.y * n.y * a, -n.y))"
    ),
    DECOMPOSE: "mat3x4(vec4(scale, 0.0), q, vec4(m[3].xyz, 0.0))",
    "Mat4::to_euler": _XYZ,
    "Quat::to_euler": _XYZ,
    "Mat4::from_euler": _MATRIX,
    "Quat::from_euler": _QUATERNION,
    "Quat::to_axis_angle": _AXIS_ANGLE,
}
_VEC4 = Type("float", (4,))
_VEC3 = Param(Type("float", (3,)))
_QUAT = Param(Type.other("Quat"))
_UNIT_INPUTS = {
    "Mat4::from_axis_angle": (_VEC3, Param(Type("float"))),
    "Mat4::from_quat": (_QUAT,),
    "Mat4::from_rotation_translation": (_QUAT, _VEC3),
    "Mat4::from_scale_rotation_translation": (_VEC3, _QUAT, _VEC3),
}


def needs_unit_input(feature: Feature) -> bool:
    """Identify the Mat4 probes that read a unit axis or quaternion at a sliding offset."""
    params = _UNIT_INPUTS.get(feature.name)
    return (
        params is not None
        and feature.language == "rust"
        and feature.group == "mat4"
        and feature.category == "function"
        and feature.stage == "compute"
        and feature.spelling == feature.name
        and not feature.target
        and not feature.extension
        and feature.signature == Signature(Type("float", (4, 4)), params)
    )


def profile(name: str) -> str:
    return rustgpu.OPTIMIZED if name.endswith("::to_euler") else ""


def counterpart(name: str) -> Signature:
    if name == BASIS:
        return Signature(Type("float", (2, 3)), (Param(Type("float", (3,))),))
    if name == DECOMPOSE:
        return Signature(Type("float", (3, 4)), (Param(Type("float", (4, 4))),))
    if name == "Mat4::to_euler":
        return Signature(_VEC4, (Param(Type("float", (4, 4))),))
    if name in ("Quat::to_axis_angle", "Quat::to_euler"):
        return Signature(_VEC4, (Param(_VEC4),))
    value = Type("float", (4, 4)) if name == "Mat4::from_euler" else _VEC4
    return Signature(value, (Param(Type("float")),) * 3)


def inputs(name: str, data, count: int):
    """Use valid signed rotations, including both sides of glam's tiny-axis cutoff."""
    import numpy as np

    if name in _UNIT_INPUTS:
        # Consecutive invocations share all but one component. Cycle the
        # magnitudes so every window has unit length, retaining the input signs.
        axis = name == "Mat4::from_axis_angle"
        start = 3 if name == "Mat4::from_scale_rotation_translation" else 0
        values = np.array((2, 3, 6) if axis else (1, 2, 4, 10), np.float32)
        values /= 7 if axis else 11
        window = data[start : start + count + len(values) - 1]
        window[:] = np.copysign(np.resize(values, window.size), window)
        return data
    if name == BASIS:
        normals = np.random.default_rng(0).normal(size=(count, 3))
        # glam requires unit normals. Include the poles and both signs of zero at the equator.
        normals[:6] = [
            (0, 0, 1),
            (0, 0, -1),
            (1, 0, 0.0),
            (1, 0, -0.0),
            (0, 1, 0),
            (0, -1, 0),
        ]
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        return normals.astype(np.float32).ravel()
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
    if name in ("Mat4::to_euler", DECOMPOSE):
        # Unit quaternions give orthonormal columns, including the two singular pitch angles.
        x, y, z, w = q.T
        m = np.zeros((count, 4, 4), np.float32)
        m[:, 0, :3] = np.column_stack(
            (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
        )
        m[:, 1, :3] = np.column_stack(
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
        )
        m[:, 2, :3] = np.column_stack(
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        )
        m[:, 3, 3] = 1
        if name == DECOMPOSE:
            # No shear or zero scales. Cover identity, reflections, unequal scales and translations.
            rng = np.random.default_rng(1)
            scale = rng.uniform(0.25, 4.0, (count, 3))
            scale[::2, 0] *= -1
            scale[:5] = [(1, 1, 1), (-1, 1, 1), (1, -2, 3), (2, 1, -0.5), (-1, -1, 1)]
            m[:, :3, :3] *= scale[:, :, None]
            m[1:, 3, :3] = rng.uniform(-4.0, 4.0, (count - 1, 3))
        return m.ravel()
    return q.astype(np.float32).ravel()


def kernel(
    feature: Feature, dialect: Dialect, baseline: bool
) -> tuple[str, tuple[str, ...]]:
    """Store all four matrix columns or all four result components, including the angle of the tuple."""
    if dialect.language not in ("rust", "crossgl") or feature.stage != "compute":
        raise ProbeError("glam rotations need a Rust or CrossGL compute kernel")
    rust = dialect.language == "rust"
    buffers = [(dialect.type(Type("float")), "fin"), (dialect.type(_VEC4), "outp")]
    if feature.name == BASIS:
        count = 3
        body = _basis(rust, feature.crossgl, baseline)
    elif feature.name == DECOMPOSE:
        count = 16
        body = _decompose(rust, feature.crossgl, baseline)
    elif feature.name.endswith("::to_euler"):
        count = 16 if feature.name == "Mat4::to_euler" else 4
        body = _to_euler(rust, count, feature.crossgl, baseline)
    elif feature.name == "Quat::to_axis_angle":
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


def _columns(rust: bool, width: int) -> list[str]:
    vector = "Vec4::new" if rust else "vec4"
    columns = []
    for start in range(0, width, 4):
        args = ", ".join(f"fin[i * {width} + {start+k}]" for k in range(4))
        columns.append(f"{vector}({args})")
    return columns


def _to_euler(rust: bool, width: int, expression: str, baseline: bool) -> list[str]:
    columns = _columns(rust, width)
    matrix = width == 16
    if rust:
        ctor = "Mat4::from_cols" if matrix else "Quat::from_vec4"
        lines = [f"let a = {ctor}({', '.join(columns)});"]
        if baseline:
            return [
                *lines,
                "outp[i] = a.x_axis;" if matrix else "outp[i] = Vec4::from(a);",
            ]
        return [
            *lines,
            "let (x, y, z) = a.to_euler(EulerRot::XYZ);",
            "outp[i] = Vec4::new(x, y, z, 0.0);",
        ]
    if matrix:
        lines = [f"mat4 m = mat4({', '.join(columns)});"]
    else:
        lines = [f"vec4 q = {columns[0]};"]
    if baseline:
        return [*lines, "outp[i] = m[0];" if matrix else "outp[i] = q;"]
    if not matrix:
        lines.append(f"mat3 m = mat3({', '.join(rotation_columns('q'))});")
    return [
        *lines,
        "float cy = sqrt(m[0].x * m[0].x + m[1].x * m[1].x);",
        # 16 * f32::EPSILON is glam's gimbal-lock threshold.
        "bool regular = cy > 0.0000019073486328125;",
        f"outp[i] = {expression};",
    ]


def _basis(rust: bool, expression: str, baseline: bool) -> list[str]:
    components = ", ".join(f"fin[i * 3 + {k}]" for k in range(3))
    if rust:
        lines = [f"let n = Vec3::new({components});"]
        if not baseline:
            lines.append("let (u, v) = n.any_orthonormal_pair();")
        return lines + [
            f"outp[i * 2 + {k}] = {'n' if baseline else axis}.extend(0.0);"
            for k, axis in enumerate(("u", "v"))
        ]
    lines = [f"vec3 n = vec3({components});"]
    if not baseline:
        lines += [
            "float side = copysign(1.0, n.z);",
            "float a = -1.0 / (side + n.z);",
            "float b = n.x * n.y * a;",
            f"mat2x3 r = {expression};",
        ]
    outputs = ("n", "n") if baseline else ("r[0]", "r[1]")
    return lines + [
        f"outp[i * 2u + {k}u] = vec4({value}, 0.0);" for k, value in enumerate(outputs)
    ]


# glam's Quat::from_rotation_axes evaluates only the selected reciprocal square root.
# Keep the branches and intermediate values. A nested vector select changes rounding
# after normalizing the axes, even with the same scalar expressions.
_ROTATION_FROM_BASIS = """
vec4 q;
if (z.z <= 0.0) {
    float d = y.y - x.x;
    float b = 1.0 - z.z;
    if (d <= 0.0) {
        float k = b - d;
        float s = 0.5 / sqrt(k);
        q = vec4(k, x.y + y.x, x.z + z.x, y.z - z.y) * s;
    } else {
        float k = b + d;
        float s = 0.5 / sqrt(k);
        q = vec4(x.y + y.x, k, y.z + z.y, z.x - x.z) * s;
    }
} else {
    float d = y.y + x.x;
    float b = 1.0 + z.z;
    if (d <= 0.0) {
        float k = b - d;
        float s = 0.5 / sqrt(k);
        q = vec4(x.z + z.x, y.z + z.y, k, x.y - y.x) * s;
    } else {
        float k = b + d;
        float s = 0.5 / sqrt(k);
        q = vec4(y.z - z.y, z.x - x.z, x.y - y.x, k) * s;
    }
}
""".strip().splitlines()


def _decompose(rust: bool, expression: str, baseline: bool) -> list[str]:
    columns = ", ".join(_columns(rust, 16))
    if rust:
        lines = [f"let m = Mat4::from_cols({columns});"]
        outputs = ["m.x_axis", "m.y_axis", "m.w_axis"]
        if not baseline:
            lines.append("let (s, q, t) = m.to_scale_rotation_translation();")
            outputs = ["s.extend(0.0)", "Vec4::from(q)", "t.extend(0.0)"]
        return lines + [
            f"outp[i * 3 + {k}] = {value};" for k, value in enumerate(outputs)
        ]
    lines = [f"mat4 m = mat4({columns});"]
    outputs = ["m[0]", "m[1]", "m[3]"]
    if not baseline:
        lines += [
            "mat3 basis = mat3(m[0].xyz, m[1].xyz, m[2].xyz);",
            "vec3 scale = vec3(length(basis[0]) * copysign(1.0, determinant(basis)), length(basis[1]), length(basis[2]));",
            "vec3 inv = vec3(1.0) / scale;",
            "vec3 x = basis[0] * inv.x;",
            "vec3 y = basis[1] * inv.y;",
            "vec3 z = basis[2] * inv.z;",
            *_ROTATION_FROM_BASIS,
            f"mat3x4 r = {expression};",
        ]
        outputs = ["r[0]", "r[1]", "r[2]"]
    return lines + [
        f"outp[i * 3u + {k}u] = {value};" for k, value in enumerate(outputs)
    ]
