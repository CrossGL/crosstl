"""The CrossGL spellings of glam's rotations, interpolations and saturating operations compute what glam's methods do.

Each spelling is parsed by the CrossGL parser and evaluated here, in float64 for the rotations and in wrapping 32-bit
integers for the saturating ones, against the mathematical definition of the method. The coverage harness
runs the spellings' Rust translations next to glam itself, which checks their rounding.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tools.coverage import rust_spellings
from tools.coverage.features import glam

_INTEGERS = {"int": np.int32, "uint": np.uint32}
_SWIZZLE = "xyzw"


def _expression(spelling: str, count: int):
    """The CrossGL AST of ``spelling`` with its holes filled by the operands ``a0``, ``a1`` and so on."""
    text = spelling.format(*(f"a{n}" for n in range(count)))
    source = (
        f"shader S {{ compute {{ float f() {{ return {text}; }} void main() {{}} }} }}"
    )
    shader = Parser(Lexer(source).get_tokens()).parse()
    (stage,) = shader.stages.values()
    (function,) = (f for f in stage.local_functions if f.name == "f")
    body = getattr(function.body, "statements", function.body)
    return body[0].value


def _integral(value) -> bool:
    return isinstance(value, (np.integer, np.ndarray)) and np.issubdtype(
        np.asarray(value).dtype, np.integer
    )


def _divide(a, b):
    if not _integral(a):
        return a / b
    if np.any(np.asarray(b) == 0):
        raise ZeroDivisionError("integer division by zero")
    quotient = np.trunc(
        np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)
    )
    return quotient.astype(np.asarray(a).dtype)[()]


_BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _divide,
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
}


def _construct(kind: str, args: list):
    if kind in _INTEGERS:
        return np.asarray(args[0]).astype(_INTEGERS[kind])[()]
    if kind in ("ivec3", "uvec3"):
        return np.array(args, dtype=_INTEGERS["uint" if kind[0] == "u" else "int"])
    parts = np.concatenate(
        [np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in args]
    )
    size = int(kind[-1])
    return np.full(size, parts[0]) if parts.size == 1 else parts


def _normalize(v):
    return v / np.linalg.norm(v)


_CALLS = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "atan": np.arctan2,
    "dot": np.dot,
    "cross": np.cross,
    "length": np.linalg.norm,
    "normalize": _normalize,
    "clamp": lambda x, low, high: min(max(x, low), high),
    "isfinite": np.isfinite,
    "isnan": np.isnan,
    "copysign": np.copysign,
    "mix": lambda a, b, s: a * (1.0 - s) + b * s,
}


def _evaluate(node, env):
    kind = type(node).__name__
    if kind == "LiteralNode":
        scalar = _INTEGERS.get(node.literal_type.name)
        return scalar(node.value) if scalar else float(node.value)
    if kind == "IdentifierNode":
        return env[node.name]
    if kind == "TernaryOpNode":
        chosen = node.true_expr if _evaluate(node.condition, env) else node.false_expr
        return _evaluate(chosen, env)
    if kind == "UnaryOpNode":
        operand = _evaluate(node.operand, env)
        return (not operand) if node.op == "!" else -operand
    if kind == "BinaryOpNode":
        left = _evaluate(node.left, env)
        if node.op in ("&&", "||"):
            if bool(left) == (node.op == "||"):
                return bool(left)
            return bool(_evaluate(node.right, env))
        return _BINARY[node.op](left, _evaluate(node.right, env))
    if kind == "MemberAccessNode":
        value = _evaluate(node.object_expr, env)
        picked = [_SWIZZLE.index(c) for c in node.member]
        return value[picked[0]] if len(picked) == 1 else value[picked]
    if kind == "ArrayAccessNode":
        return _evaluate(node.array_expr, env)[_evaluate(node.index_expr, env)]
    if kind == "FunctionCallNode":
        name = node.function.name
        args = [_evaluate(a, env) for a in node.args]
        if name in _CALLS:
            return _CALLS[name](*args)
        return _construct(name, args)
    raise AssertionError(f"no evaluation for {kind}")


def evaluate(spelling, *operands):
    """``spelling``, a CrossGL expression with holes, evaluated for ``operands``."""
    if isinstance(spelling, tuple):
        spelling = spelling[0]
    env = {f"a{n}": operand for n, operand in enumerate(operands)}
    with np.errstate(over="ignore"):
        return _evaluate(_expression(spelling, len(operands)), env)


def _rotate(q, v):
    """``v`` rotated by the unit quaternion ``q`` (x, y, z, w)."""
    return v + 2.0 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)


def _axis_angle(axis, angle):
    return np.concatenate(
        [_normalize(axis) * math.sin(angle / 2), [math.cos(angle / 2)]]
    )


def _angle(a, b):
    return math.acos(
        np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)
    )


def _slerp(q0, q1, t):
    angle = math.acos(np.clip(np.dot(q0, q1), -1.0, 1.0))
    return (q0 * math.sin((1 - t) * angle) + q1 * math.sin(t * angle)) / math.sin(angle)


def _same_rotation(q, expected):
    return np.allclose(q, expected, atol=1e-5) or np.allclose(q, -expected, atol=1e-5)


RNG = np.random.default_rng(7)
VECTORS = [RNG.uniform(-4.0, 4.0, 3) for _ in range(12)]
QUATERNIONS = [
    _axis_angle(RNG.normal(size=3), RNG.uniform(-3.0, 3.0)) for _ in range(12)
]


def test_glams_approximate_arc_cosine_is_an_arc_cosine():
    spelling = rust_spellings.acos_approx("{0}")
    for value in np.linspace(-1.0, 1.0, 81):
        assert evaluate(spelling, value) == pytest.approx(math.acos(value), abs=2e-6)
    # glam clamps the cosine to [-1, 1].
    assert evaluate(spelling, 1.5) == 0.0
    assert evaluate(spelling, -1.5) == pytest.approx(math.pi)


def test_vec3_angles_and_rotations_are_glams():
    table = rust_spellings.OTHER_NAMES
    for a, b in zip(VECTORS, VECTORS[1:]):
        assert evaluate(table["Vec3::angle_between"], a, b) == pytest.approx(
            _angle(a, b), abs=1e-5
        )
        axis = _normalize(b)
        rotated = evaluate(table["Vec3::rotate_axis"], a, axis, 0.7)
        assert np.allclose(rotated, _rotate(_axis_angle(axis, 0.7), a), atol=1e-4)
        # rotate_towards turns a by at most the angle, keeping its length, and reaches b's direction.
        towards = evaluate(table["Vec3::rotate_towards"], a, b, 0.25)
        assert _angle(a, towards) == pytest.approx(min(0.25, _angle(a, b)), abs=1e-4)
        assert np.linalg.norm(towards) == pytest.approx(np.linalg.norm(a), rel=1e-5)
        reached = evaluate(table["Vec3::rotate_towards"], a, b, 4.0)
        assert np.allclose(_normalize(reached), _normalize(b), atol=1e-4)
        # slerp interpolates the direction by angle and the length linearly.
        half = evaluate(table["Vec3::slerp"], a, b, 0.5)
        assert _angle(a, half) == pytest.approx(_angle(a, b) / 2, abs=1e-4)
        lengths = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
        assert np.linalg.norm(half) == pytest.approx(lengths, rel=1e-5)
        assert np.allclose(evaluate(table["Vec3::slerp"], a, b, 1.0), b, atol=1e-4)
    # Parallel vectors interpolate linearly, and opposite ones turn half way about an orthogonal axis.
    a = VECTORS[0]
    assert np.allclose(evaluate(table["Vec3::slerp"], a, 2.0 * a, 0.5), 1.5 * a)
    opposite = evaluate(table["Vec3::slerp"], a, -a, 0.5)
    assert abs(np.dot(opposite, a)) < 1e-4
    assert np.linalg.norm(opposite) == pytest.approx(np.linalg.norm(a), rel=1e-5)


def test_quaternion_interpolations_are_glams():
    table = glam.SPELLINGS
    for q0, q1 in zip(QUATERNIONS, QUATERNIONS[1:]):
        near = q1 if np.dot(q0, q1) >= 0.0 else -q1
        expected = _slerp(q0, near, 0.3)
        assert np.allclose(
            evaluate(table["Quat::slerp"], q0, q1, 0.3), expected, atol=1e-5
        )
        expected = _slerp(q0, q1, 0.3)
        assert np.allclose(
            evaluate(table["Quat::slerp_long"], q0, q1, 0.3), expected, atol=1e-5
        )
        angle = 2.0 * math.acos(min(abs(np.dot(q0, q1)), 1.0))
        assert evaluate(table["Quat::angle_between"], q0, q1) == pytest.approx(
            angle, abs=1e-5
        )
        step = evaluate(table["Quat::rotate_towards"], q0, q1, 0.1)
        assert evaluate(table["Quat::angle_between"], q0, step) == pytest.approx(
            min(0.1, angle), abs=1e-4
        )
        # A whole step reaches q1, or -q1, the same rotation, when that is nearer.
        assert _same_rotation(evaluate(table["Quat::rotate_towards"], q0, q1, 7.0), q1)
    # Near-equal quaternions interpolate linearly and normalize.
    q = QUATERNIONS[0]
    assert np.allclose(evaluate(table["Quat::slerp"], q, q, 0.5), q)


def test_quaternions_from_rotations_are_glams():
    table = glam.SPELLINGS
    for q in QUATERNIONS:
        columns = np.array([_rotate(q, e) for e in np.eye(3)])
        for name, operand in (
            ("Quat::from_mat3", columns),
            ("Quat::from_mat3a", columns),
            ("Quat::from_affine3", columns),
            ("Quat::from_affine3a", columns),
            ("Quat::from_mat4", np.pad(columns, ((0, 1), (0, 1)))),
        ):
            assert _same_rotation(evaluate(table[name], operand), q), name
        assert _same_rotation(evaluate(table["Quat::from_rotation_axes"], *columns), q)
        axis, angle = q[:3] / np.linalg.norm(q[:3]), 2.0 * math.atan2(
            np.linalg.norm(q[:3]), q[3]
        )
        assert np.allclose(
            evaluate(table["Quat::to_scaled_axis"], q), axis * angle, atol=1e-5
        )
    assert np.allclose(
        evaluate(table["Quat::to_scaled_axis"], np.array([0, 0, 0, 1.0])), 0.0
    )
    assert evaluate(table["Quat::is_near_identity"], np.array([0, 0, 0, 1.0]))
    assert not evaluate(table["Quat::is_near_identity"], QUATERNIONS[0])


def test_quaternions_between_vectors_are_glams():
    table = glam.SPELLINGS
    for a, b in zip(VECTORS, VECTORS[1:]):
        a, b = _normalize(a), _normalize(b)
        arc = evaluate(table["Quat::from_rotation_arc"], a, b)
        assert np.allclose(_rotate(arc, a), b, atol=1e-5)
        colinear = evaluate(table["Quat::from_rotation_arc_colinear"], a, b)
        assert np.allclose(
            _rotate(colinear, a), b if np.dot(a, b) >= 0 else -b, atol=1e-5
        )
        flat = evaluate(
            table["Quat::from_rotation_arc_2d"], _normalize(a[:2]), _normalize(b[:2])
        )
        turned = _rotate(flat, np.append(_normalize(a[:2]), 0.0))
        assert np.allclose(turned, np.append(_normalize(b[:2]), 0.0), atol=1e-5)
    a = _normalize(VECTORS[0])
    assert np.allclose(evaluate(table["Quat::from_rotation_arc"], a, a), [0, 0, 0, 1])
    half_turn = evaluate(table["Quat::from_rotation_arc"], a, -a)
    assert np.allclose(_rotate(half_turn, a), -a, atol=1e-5)


_MAX, _MIN = 2**31 - 1, -(2**31)


@pytest.mark.parametrize(
    "a, b",
    [
        (5, 7),
        (_MAX - 3, 10),
        (-5, 3),
        (_MIN, 2**32 - 1),
        (_MIN, 0),
        (_MAX, 2**32 - 1),
        (-1, 2**31),
    ],
)
def test_saturating_addition_of_a_signed_integer_saturates(a, b):
    table = glam.SPELLINGS
    unsigned = np.array([b, 0, 1], dtype=np.uint32)
    signed = np.array([a, 0, 1], dtype=np.int32)
    assert int(
        evaluate(table["UVec3::saturating_add_signed"], unsigned, signed)[0]
    ) == min(max(a + b, 0), 2**32 - 1)


def test_saturating_division_saturates_only_the_overflowing_quotient():
    spelling = glam.SPELLINGS["IVec3::saturating_div"]
    lhs = np.array([_MIN, -7, 7], dtype=np.int32)
    rhs = np.array([-1, 2, -2], dtype=np.int32)
    assert evaluate(spelling, lhs, rhs).tolist() == [_MAX, -3, -3]
    with pytest.raises(ZeroDivisionError):
        evaluate(spelling, lhs, np.array([1, 0, 1], dtype=np.int32))


def test_xyz_euler_constructors_match_three_elementary_rotations():
    from tools.coverage.rust_rotations import EXPRESSIONS

    matrix = _expression(EXPRESSIONS["Mat4::from_euler"], 0)
    quaternion = _expression(EXPRESSIONS["Quat::from_euler"], 0)
    for angles in [np.zeros(3), np.array([0.3, np.pi / 2, -1.4]), *VECTORS]:
        expected = np.eye(4)
        for axis, theta in enumerate(angles):
            i, j = (axis + 1) % 3, (axis + 2) % 3
            rotation = np.eye(4)
            rotation[i, i] = rotation[j, j] = math.cos(theta)
            rotation[i, j] = -math.sin(theta)
            rotation[j, i] = math.sin(theta)
            expected = expected @ rotation
        columns = _evaluate(matrix, {"s": np.sin(angles), "c": np.cos(angles)})
        np.testing.assert_allclose(columns.reshape(4, 4).T, expected, atol=1e-12)
        half = angles * np.array([0.5, -0.5, 0.5])
        q = _evaluate(quaternion, {"s": np.sin(half), "c": np.cos(half)})
        for axis, vector in enumerate(np.eye(3)):
            np.testing.assert_allclose(
                _rotate(q, vector), expected[:3, axis], atol=1e-12
            )


def test_quaternion_axis_angle_reconstructs_both_signs_and_has_a_defined_tiny_axis():
    from tools.coverage.rust_rotations import EXPRESSIONS

    formula = _expression(EXPRESSIONS["Quat::to_axis_angle"], 0)
    for q in QUATERNIONS:
        for signed in (q, -q):
            result = _evaluate(
                formula, {"q": signed, "len": np.linalg.norm(signed[:3])}
            )
            np.testing.assert_allclose(
                _axis_angle(result[:3], result[3]), signed, atol=1e-12
            )
    for size in (0, 1e-9, 1e-8):
        q = np.array([0, size, 0, 1])
        result = _evaluate(formula, {"q": q, "len": size})
        if size < 1e-8:
            np.testing.assert_array_equal(result, [1, 0, 0, 0])
        else:
            np.testing.assert_allclose(
                result, [0, 1, 0, 2 * math.atan(size)], atol=1e-16
            )
