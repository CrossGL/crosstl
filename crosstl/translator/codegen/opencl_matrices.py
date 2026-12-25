"""Matrices of the OpenCL C emitter.

OpenCL C has no matrix types (OpenCL C 3.0 section 6.3), so a CrossGL ``matCxR`` is a structure of its columns,
``cgl_float4x4 { float4 c[4]; }``: C columns of R rows, which std430 and MSL place alike. ``m[i]`` is ``m.c[i]``, and
each operation is a small helper written once for the shapes a program uses. Arithmetic follows GLSL 4.60 section 5.9:
``*`` with a matrix operand is the linear-algebra product, and the other operators work on each component.
"""

from __future__ import annotations

import re

from .. import ast as A
from .opencl_refusals import refuse
from .opencl_types import BOOL, CLType, spell, value

__all__ = ["OpenCLMatrixMixin", "matrix_from_name", "matrix_type"]

_NAME = re.compile(r"(?:(d|f16)?mat([234])(?:x([234]))?|(float|double|half)([234])x\5)")
_BITS = {None: 32, "d": 64, "f16": 16, "float": 32, "double": 64, "half": 16}
MATRIX_FUNCTIONS = frozenset(
    {"transpose", "determinant", "inverse", "matrixCompMult", "outerProduct"}
)


def matrix_type(bits, columns, rows):
    return CLType("matrix", element=value("f", bits, rows), size=columns)


def matrix_from_name(name):
    """The type a CrossGL matrix name such as ``mat3x2`` or ``float4x4`` denotes, or None."""
    match = _NAME.fullmatch(name)
    if match is None:
        return None
    prefix, columns, rows, scalar, size = match.groups()
    if scalar is not None:
        return matrix_type(_BITS[scalar], int(size), int(size))
    return matrix_type(_BITS[prefix], int(columns), int(rows or columns))


def _define(result, name, parameters, body):
    head = f"{spell(result)} {name}({', '.join(parameters)})"
    return name, "\n".join([f"{head};", f"{head} {{", *body, "}"])


def _columns(t, item):
    return [f"    r.c[{i}] = {item(i)};" for i in range(t.size)]


def _minor(rows, columns, at):
    """The determinant of the listed rows and columns, expanded along the first column."""
    if len(rows) == 1:
        return at(columns[0], rows[0])
    terms = []
    for k, row in enumerate(rows):
        rest = [r for r in rows if r != row]
        term = f"{at(columns[0], row)} * {_minor(rest, columns[1:], at)}"
        terms.append(f"{'-' if k % 2 else '+'} {term}")
    return f"({' '.join(terms).removeprefix('+ ')})"


class OpenCLMatrixMixin:
    """Lowers matrix operators, constructors and functions."""

    def matrix_helper(self, name, result, parameters, body):
        """Call-ready name of the helper ``name``; ``body`` returns its lines the first time."""

        def build():
            return _define(
                result,
                name,
                [f"{spell(t)} {parameter}" for parameter, t in parameters],
                body(),
            )

        return self.require_built_helper(("matrix", name), build)

    def note_matrix(self, t):
        self.note_type(t.element.scalar())

    # Operators ----------------------------------------------------------------------------------------------------
    def matrix_binary(self, op, left, lt, right, rt):
        """``left op right`` where an operand is a matrix."""
        matrix = lt if lt.kind == "matrix" else rt
        self.note_matrix(matrix)
        if lt.kind == rt.kind == "matrix" and lt.element.value.bits != (
            rt.element.value.bits
        ):
            refuse(f"operator: {op} of matrices of different component types")
        if op in ("==", "!="):
            if lt != rt:
                refuse(f"operator: {op} of matrices of different sizes")
            name = self.matrix_helper(
                f"cgl_equal_{_suffix(lt)}",
                BOOL,
                [("a", lt), ("b", lt)],
                lambda: [
                    "    return "
                    + " && ".join(f"all(a.c[{i}] == b.c[{i}])" for i in range(lt.size))
                    + ";"
                ],
            )
            text = f"{name}({left}, {right})"
            return (f"(!{text})" if op == "!=" else text), BOOL
        if op == "*" and lt.kind == rt.kind == "matrix":
            return self._product(left, lt, right, rt)
        if (
            op == "*"
            and "value" in (lt.kind, rt.kind)
            and not (lt.is_scalar or rt.is_scalar)
        ):
            return self._vector_product(left, lt, right, rt)
        if op not in ("+", "-", "*", "/"):
            refuse(f"operator: {op} on matrix operands")
        return self._componentwise(op, left, lt, right, rt)

    def _componentwise(self, op, left, lt, right, rt):
        matrix = lt if lt.kind == "matrix" else rt
        scalar = matrix.element.scalar()
        kinds = []
        texts = []
        for text, t in ((left, lt), (right, rt)):
            if t.kind == "matrix":
                if t != matrix:
                    refuse(f"operator: {op} of matrices of different sizes")
                kinds.append(t)
                texts.append(text)
            elif t.is_scalar:
                kinds.append(scalar)
                texts.append(self.converted(text, t, scalar))
            else:
                refuse(f"operator: {op} of a matrix and a {t.kind} value")
        word = {"+": "add", "-": "subtract", "*": "scale", "/": "divide"}[op]
        name = f"cgl_{word}_" + "_".join(
            _suffix(t) if t.kind == "matrix" else spell(t) for t in kinds
        )

        def body():
            a, b = (
                (
                    (lambda i, p=p: f"{p}.c[{i}]")
                    if t.kind == "matrix"
                    else (lambda i, p=p: p)
                )
                for p, t in zip("ab", kinds)
            )
            return [
                f"    {spell(matrix)} r;",
                *_columns(matrix, lambda i: f"{a(i)} {op} {b(i)}"),
                "    return r;",
            ]

        helper = self.matrix_helper(name, matrix, list(zip("ab", kinds)), body)
        return f"{helper}({', '.join(texts)})", matrix

    def _vector_product(self, left, lt, right, rt):
        """``M * v``, the sum of the columns by the lanes, and ``v * M``, the dot product with each column."""
        matrix, vector = (lt, rt) if lt.kind == "matrix" else (rt, lt)
        element = matrix.element
        lanes = matrix.size if lt.kind == "matrix" else element.lanes
        if not vector.is_value or vector.lanes != lanes:
            refuse(
                f"operator: * of a {_suffix(matrix)} matrix and a {vector.kind} of {vector.lanes} lanes"
            )
        given = element.with_lanes(lanes)
        if lt.kind == "matrix":
            right = self.converted(right, rt, given)
            text = " + ".join(f"m.c[{i}] * v.{'xyzw'[i]}" for i in range(matrix.size))
            result = element
            name = f"cgl_multiply_{_suffix(matrix)}_{spell(given)}"
            parameters = [("m", matrix), ("v", given)]
        else:
            left = self.converted(left, lt, given)
            result = element.with_lanes(matrix.size)
            text = (
                f"({spell(result)})("
                + ", ".join(f"dot(v, m.c[{i}])" for i in range(matrix.size))
                + ")"
            )
            name = f"cgl_multiply_{spell(given)}_{_suffix(matrix)}"
            parameters = [("v", given), ("m", matrix)]
        helper = self.matrix_helper(
            name, result, parameters, lambda: [f"    return {text};"]
        )
        return f"{helper}({left}, {right})", result

    def _product(self, left, lt, right, rt):
        if lt.size != rt.element.lanes:
            refuse(
                f"operator: * of a {_suffix(lt)} and a {_suffix(rt)} matrix, whose sizes do not match"
            )
        result = CLType("matrix", element=lt.element, size=rt.size)

        def column(i):
            return " + ".join(
                f"a.c[{k}] * b.c[{i}].{'xyzw'[k]}" for k in range(lt.size)
            )

        helper = self.matrix_helper(
            f"cgl_multiply_{_suffix(lt)}_{_suffix(rt)}",
            result,
            [("a", lt), ("b", rt)],
            lambda: [
                f"    {spell(result)} r;",
                *_columns(result, column),
                "    return r;",
            ],
        )
        return f"{helper}({left}, {right})", result

    def matrix_negation(self, text, t):
        self.note_matrix(t)
        helper = self.matrix_helper(
            f"cgl_negate_{_suffix(t)}",
            t,
            [("a", t)],
            lambda: [
                f"    {spell(t)} r;",
                *_columns(t, lambda i: f"-a.c[{i}]"),
                "    return r;",
            ],
        )
        return f"{helper}({text})", t

    # Constructors -------------------------------------------------------------------------------------------------
    def matrix_constructor(self, t, arguments):
        """``matCxR(...)``: a diagonal, another matrix's components, or the components in column order."""
        self.note_matrix(t)
        if not arguments:
            return f"(({spell(t)}){{{{0}}}})", t
        rendered = [self.expression(argument) for argument in arguments]
        if len(rendered) == 1:
            text, source = rendered[0]
            if source == t:
                return text, t
            if source.kind == "matrix":
                return self._resized(t, text, source), t
            if source.is_scalar and len(self.scopes) > 1:
                return self._diagonal(t, text, source), t
        if len(rendered) == 1 and rendered[0][1].is_scalar:
            # A program constant, whose initializer C allows no function call in.
            text = self.converted(*rendered[0], t.element.scalar())
            columns = [
                _lanes(t, [text if row == i else "0" for row in range(t.element.lanes)])
                for i in range(t.size)
            ]
        else:
            columns = self._constant_columns(t, rendered)
        if columns is None and len(self.scopes) == 1:
            refuse(
                "constant: a matrix constant is given neither by its scalars nor by its columns"
            )
        if columns is None:
            return self._from_components(t, rendered), t
        return f"(({spell(t)}){{{{{', '.join(columns)}}}}})", t

    def _constant_columns(self, t, rendered):
        """The columns that ``t.size`` vectors, or a scalar for each component, give; None for another mix."""
        rows = t.element.lanes
        if len(rendered) == t.size and all(
            source.is_value and source.lanes == rows for _, source in rendered
        ):
            return [self.converted(x, source, t.element) for x, source in rendered]
        if len(rendered) == t.size * rows and all(s.is_scalar for _, s in rendered):
            scalars = [self.converted(x, s, t.element.scalar()) for x, s in rendered]
            return [
                _lanes(t, scalars[i * rows : (i + 1) * rows]) for i in range(t.size)
            ]
        return None

    def _diagonal(self, t, text, source):
        scalar = t.element.scalar()

        def column(i):
            return _lanes(
                t, ["s" if row == i else "0" for row in range(t.element.lanes)]
            )

        helper = self.matrix_helper(
            f"cgl_diagonal_{_suffix(t)}",
            t,
            [("s", scalar)],
            lambda: [f"    {spell(t)} r;", *_columns(t, column), "    return r;"],
        )
        return f"{helper}({self.converted(text, source, scalar)})"

    def _resized(self, t, text, source):
        """``matN(m)``: the components both have, and the identity's elsewhere (GLSL 4.60 section 5.4.2)."""
        self.note_matrix(source)
        rows = t.element.lanes

        def column(i):
            if i >= source.size:
                return _lanes(t, ["1" if row == i else "0" for row in range(rows)])
            shared = min(rows, source.element.lanes)
            inner = f"m.c[{i}]"
            if shared < source.element.lanes:
                inner = f"{inner}.{'xyzw'[:shared]}"
            inner = self.converted(
                inner,
                source.element.with_lanes(shared),
                t.element.with_lanes(shared),
            )
            rest = ["1" if row == i else "0" for row in range(shared, rows)]
            return _lanes(t, [inner, *rest]) if rest else inner

        helper = self.matrix_helper(
            f"cgl_{_suffix(t)}_from_{_suffix(source)}",
            t,
            [("m", source)],
            lambda: [f"    {spell(t)} r;", *_columns(t, column), "    return r;"],
        )
        return f"{helper}({text})"

    def _from_components(self, t, rendered):
        rows = t.element.lanes
        scalar = t.element.scalar()
        components, parameters, texts = [], [], []
        for index, (text, source) in enumerate(rendered):
            if not source.is_value:
                refuse(f"constructor: a {source.kind} argument of a matrix")
            target = scalar if source.is_scalar else scalar.with_lanes(source.lanes)
            parameter = f"a{index}"
            parameters.append((parameter, target))
            texts.append(self.converted(text, source, target))
            components += (
                [parameter]
                if source.is_scalar
                else [f"{parameter}.{c}" for c in "xyzw"[: source.lanes]]
            )
        last = 1 if rendered[-1][1].is_scalar else rendered[-1][1].lanes
        total = t.size * rows
        if not total <= len(components) < total + last:
            refuse(
                f"constructor: a {_suffix(t)} matrix needs {total} components, got {len(components)}"
            )
        name = f"cgl_{_suffix(t)}_from_" + "_".join(spell(p) for _, p in parameters)
        helper = self.matrix_helper(
            name,
            t,
            parameters,
            lambda: [
                f"    {spell(t)} r;",
                *_columns(
                    t, lambda i: _lanes(t, components[i * rows : (i + 1) * rows])
                ),
                "    return r;",
            ],
        )
        return f"{helper}({', '.join(texts)})"

    # Functions ----------------------------------------------------------------------------------------------------
    def matrix_call(self, name, arguments):
        """A matrix built-in function, or None when ``name`` is none."""
        if name not in MATRIX_FUNCTIONS:
            return None
        rendered = [self.expression(argument) for argument in arguments]
        expected = 2 if name in ("matrixCompMult", "outerProduct") else 1
        if len(rendered) != expected:
            refuse(f"function: {name} takes {expected} arguments")
        text, t = rendered[0]
        if name == "outerProduct":
            return self._outer_product(rendered)
        if t.kind != "matrix":
            refuse(f"function: {name} of a {t.kind} value")
        self.note_matrix(t)
        if name == "matrixCompMult":
            if rendered[1][1] != t:
                refuse("function: matrixCompMult of matrices of different sizes")
            helper = self.matrix_helper(
                f"cgl_componentwise_{_suffix(t)}",
                t,
                [("a", t), ("b", t)],
                lambda: [
                    f"    {spell(t)} r;",
                    *_columns(t, lambda i: f"a.c[{i}] * b.c[{i}]"),
                    "    return r;",
                ],
            )
            return f"{helper}({text}, {rendered[1][0]})", t
        if name == "transpose":
            return self._transpose(text, t)
        if t.size != t.element.lanes:
            refuse(f"function: {name} of a matrix that is not square")
        if name == "determinant":
            return f"{self._determinant(t)}({text})", t.element.scalar()
        return self._inverse(text, t)

    def _transpose(self, text, t):
        result = CLType(
            "matrix", element=t.element.with_lanes(t.size), size=t.element.lanes
        )

        def column(i):
            return _lanes(result, [f"m.c[{k}].{'xyzw'[i]}" for k in range(t.size)])

        helper = self.matrix_helper(
            f"cgl_transpose_{_suffix(t)}",
            result,
            [("m", t)],
            lambda: [
                f"    {spell(result)} r;",
                *_columns(result, column),
                "    return r;",
            ],
        )
        return f"{helper}({text})", result

    def _outer_product(self, rendered):
        (left, lt), (right, rt) = rendered
        if not (lt.is_vector and rt.is_vector and lt.is_float and rt.is_float):
            refuse("function: outerProduct takes two float vectors")
        if lt.value.bits != rt.value.bits:
            refuse("function: outerProduct of vectors of different component types")
        t = CLType("matrix", element=lt, size=rt.lanes)
        self.note_matrix(t)
        helper = self.matrix_helper(
            f"cgl_outer_product_{_suffix(t)}",
            t,
            [("a", lt), ("b", rt)],
            lambda: [
                f"    {spell(t)} r;",
                *_columns(t, lambda i: f"a * b.{'xyzw'[i]}"),
                "    return r;",
            ],
        )
        return f"{helper}({left}, {right})", t

    def _determinant(self, t):
        every = list(range(t.size))
        return self.matrix_helper(
            f"cgl_determinant_{_suffix(t)}",
            t.element.scalar(),
            [("m", t)],
            lambda: [f"    return {_minor(every, every, _component)};"],
        )

    def _inverse(self, text, t):
        """The adjugate over the determinant."""
        every = list(range(t.size))
        determinant = self._determinant(t)

        def cofactor(column, row):
            rows = [r for r in every if r != column]
            columns = [c for c in every if c != row]
            sign = "-" if (row + column) % 2 else ""
            return f"{sign}{_minor(rows, columns, _component)}"

        helper = self.matrix_helper(
            f"cgl_inverse_{_suffix(t)}",
            t,
            [("m", t)],
            lambda: [
                f"    {spell(t.element.scalar())} d = {determinant}(m);",
                f"    {spell(t)} r;",
                *_columns(
                    t,
                    lambda i: _lanes(t, [cofactor(i, row) for row in every]) + " / d",
                ),
                "    return r;",
            ],
        )
        return f"{helper}({text})", t

    def is_matrix_constructor(self, node):
        if isinstance(node, A.ConstructorNode):
            return isinstance(node.constructor_type, A.MatrixType)
        name = getattr(getattr(node, "function", None), "name", None)
        return isinstance(name, str) and matrix_from_name(name) is not None


def _component(column, row):
    return f"m.c[{column}].{'xyzw'[row]}"


def _lanes(t, parts):
    return f"({spell(t.element)})({', '.join(parts)})"


def _suffix(t):
    """``float4x4``: the shape in a helper's name."""
    return spell(t).removeprefix("cgl_")
