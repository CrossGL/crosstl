"""Rewrites OpenCL C's vectors of 8 and 16 components before the program is converted to CrossGL.

:func:`expand_wide_vectors` gives every such value the structure type of :mod:`.wide_vector_functions`, and writes what
the program does with it (OpenCL C 3.0 sections 6.3 to 6.5 and 6.15) as calls and member accesses:

- operators, conversions, bit casts and the componentwise built-in functions apply to both halves;
- a component selection becomes a path of halves (``v.sB`` is ``v.hi.lo.w``), or a call that gathers components from
  several quarters. An assignment to such components replaces the whole vector;
- ``vload8``, ``vload_half16`` and the like become loads and stores of vectors of 4;
- the arithmetic result, and the integer vector that a comparison gives, follow the operands' declared types.

A use that is not listed, such as ``shuffle``, is refused with the type of the vector. A program without wide vectors is
not changed.
"""

from __future__ import annotations

import copy
import math
import re

from crosstl.backend.HIP.HipAst import (
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    UnaryOpNode,
)

from .address_spaces import node_kind, strings, walk
from .event_copies import _BODY_FIELDS, _is_repeatable
from .OpenCLLexer import OpenCLLexer
from .vector_components import (
    OpenCLVectorComponentMixin,
    OpenCLVectorComponentUnsupportedError,
    selected_components,
)
from .wide_vector_functions import SCALAR_BYTES, WideFunctions, component

__all__ = ["expand_wide_vectors"]

_SCALARS = "|".join(SCALAR_BYTES)
_WIDE_NAME = re.compile(rf"\b(?P<scalar>{_SCALARS})(?P<lanes>8|16)\b")
_WIDE_USE = re.compile(
    rf"\b(?:(?:convert_|as_)?(?:{_SCALARS})(?:8|16)(?:_\w+)?|v(?:load|store)a?(?:_half)?(?:8|16)(?:_\w+)?)\b"
)
_VALUE = re.compile(rf"(?P<scalar>{_SCALARS})(?P<lanes>2|3|4|8|16)?")
_QUALIFIERS = re.compile(
    r"\b(?:const|volatile|restrict|__\w+?__|__(?:global|local|private|constant|generic|const)|global|local|private"
    r"|constant|generic|struct|static|register)\b"
)
_LONG_NAMES = {
    "unsigned char": "uchar",
    "unsigned short": "ushort",
    "unsigned int": "uint",
    "unsigned long": "ulong",
    "unsigned": "uint",
    "size_t": "ulong",
    "bool": "int",
}
_CONVERSION = re.compile(
    rf"convert_(?P<scalar>{_SCALARS})(?P<lanes>8|16)(?P<mode>_\w+)?"
)
_CAST = re.compile(rf"as_(?P<scalar>{_SCALARS})(?P<lanes>2|3|4|8|16)?")
_MEMORY = re.compile(
    r"v(?P<way>load|store)(?P<half>a?_half)?(?P<lanes>8|16)(?P<mode>_rt[ezpn])?"
)
_NUMBER = re.compile(r"(?:0[xX][0-9a-fA-F]+|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)[\w.]*")
_SIGNED = {1: "char", 2: "short", 4: "int", 8: "long"}
_OPERATORS = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "%": "rem",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shl",
    ">>": "shr",
}
_RELATIONS = {
    "<": "lt",
    ">": "gt",
    "<=": "le",
    ">=": "ge",
    "==": "eq",
    "!=": "ne",
    "&&": "land",
    "||": "lor",
}
_UNARY = {"-": "neg", "~": "not", "!": "lnot"}
_RELATIONAL_CALLS = frozenset(
    "isequal isnotequal isgreater isgreaterequal isless islessequal islessgreater isfinite isinf isnan isnormal "
    "isordered isunordered signbit".split()
)
_COMPONENTWISE = (
    OpenCLVectorComponentMixin.OPENCL_GENERIC_ARGUMENT_TYPE_FUNCTIONS
    - {"cross", "normalize", "fast_normalize"}
) | frozenset(
    "acospi asinpi atanpi atan2pi cospi sinpi tanpi erf erfc expm1 log1p logb ldexp lgamma maxmag minmag nextafter "
    "remainder rootn tgamma native_divide native_exp2 native_exp10 native_log2 native_log10 native_powr native_tan "
    "half_cos half_divide half_exp half_exp2 half_exp10 half_log half_log2 half_log10 half_powr half_recip half_rsqrt "
    "half_sin half_sqrt half_tan abs_diff add_sat sub_sat hadd rhadd clz ctz popcount mad_hi mad_sat mul_hi rotate "
    "mul24 mad24 bitselect select".split()
)
# Functions that also write a value through their last argument, and the type of its components if not the operand's.
_WRITING_CALLS = {
    "fract": None,
    "modf": None,
    "sincos": None,
    "frexp": "int",
    "lgamma_r": "int",
    "remquo": "int",
}
_TYPE_FIELDS = ("vtype", "return_type", "target_type", "alias_type", "type_name")


def expand_wide_vectors(program):
    """``program`` without wide vectors: a rewritten copy, or the program itself when it has none."""
    if not any(_WIDE_USE.search(text) for text in strings(program.statements)):
        return program
    program = copy.deepcopy(program)
    expansion = _Expansion(program)
    statements = [
        made for item in program.statements for made in expansion.top_level(item)
    ]
    definitions = _parsed("\n".join(expansion.functions.sources.values()))
    program.statements = definitions + statements
    return program


def _parsed(source):
    # The parser module imports the converter's package, which imports this module.
    from .OpenCLParser import OpenCLParser

    return OpenCLParser(OpenCLLexer(source).tokenize()).parse().statements


def _is_node(value):
    return hasattr(value, "__dict__")


class _Expansion:
    def __init__(self, program):
        self.functions = WideFunctions()
        self.scopes = [{}]
        self.aliases, self.records, self.signatures = {}, {}, {}
        self.result_type = None
        self.constant = False
        self.temporaries = 0
        self.names = set(strings(program.statements))
        self.rewritten = {}
        for node in program.statements:
            kind = node_kind(node)
            if kind == "TypeAliasNode":
                self.aliases[node.name] = str(node.alias_type)
            elif kind == "StructNode":
                self.records[node.name] = {
                    member.name: str(member.vtype)
                    for member in node.members or []
                    if hasattr(member, "vtype")
                }
            elif isinstance(getattr(node, "params", None), list):
                self.signatures[node.name] = (
                    str(node.return_type),
                    [self._parameter(parameter)[1] for parameter in node.params],
                )
        self.initialized = {
            self.resolved(str(node.vtype).split("[")[0])
            for node in walk(program.statements)
            if node_kind(node) == "VariableNode"
            and isinstance(getattr(node, "value", None), InitializerListNode)
        }

    def resolved(self, type_text):
        """``type_text`` without qualifiers and with its ``typedef`` names replaced."""
        text = " ".join(_QUALIFIERS.sub(" ", type_text or "").split())
        seen = set()
        while text in self.aliases and text not in seen:
            seen.add(text)
            text = " ".join(_QUALIFIERS.sub(" ", self.aliases[text]).split())
        return text

    # Types -----------------------------------------------------------------------------------------------------
    def value(self, type_text):
        """``(scalar, lanes)`` of a number or vector type, or ``None``."""
        if not type_text:
            return None
        text = self.resolved(type_text)
        if text in _LONG_NAMES:
            text = _LONG_NAMES[text]
        match = _VALUE.fullmatch(text)
        return (match["scalar"], int(match["lanes"] or 1)) if match else None

    def wide(self, type_text):
        value = self.value(type_text)
        return value if value is not None and value[1] > 4 else None

    def renamed(self, type_text):
        """``type_text`` with the names of wide vectors replaced by those of their structures."""
        return _WIDE_NAME.sub(
            lambda match: self.functions.spelled(match["scalar"], int(match["lanes"])),
            str(type_text),
        )

    def element(self, type_text):
        """The type of what a pointer or array of ``type_text`` holds."""
        text = (type_text or "").strip()
        if text in self.aliases:
            text = self.aliases[text].strip()
        array = re.match(r"(?P<base>[^\[]*)\[[^\]]*\](?P<rest>.*)", text)
        if array is not None:
            return array["base"].strip() + array["rest"]
        text = re.sub(
            r"\s*\b(?:const|volatile|restrict|__restrict(?:__)?)\s*$", "", text
        )
        return text[:-1].strip() if text.endswith("*") else None

    def declared(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    @staticmethod
    def _parameter(parameter):
        if isinstance(parameter, dict):
            return parameter.get("name"), str(parameter.get("type"))
        return parameter.name, str(parameter.vtype)

    def refuse(self, what, value):
        raise OpenCLVectorComponentUnsupportedError(
            f"{what} takes a vector of {value[1]} components ({value[0]}{value[1]}), which CrossGL holds as a "
            "structure of two halves"
        )

    # Statements ------------------------------------------------------------------------------------------------
    def top_level(self, node):
        if isinstance(getattr(node, "params", None), list):
            self.function(node)
            return [node]
        if node_kind(node) == "VariableNode":
            self.constant = True
            try:
                return self.statement(node)
            finally:
                self.constant = False
        if node_kind(node) == "StructNode" and node.members:
            self.pad(node)
        for member in getattr(node, "members", None) or []:
            self.rename_fields(member)
        self.rename_fields(node)
        return [node]

    def pad(self, node):
        """Declare the padding before and after wide members, whose structures are aligned to a quarter only.

        A structure with a member of unknown size, with an attribute such as ``packed``, or one that a brace list
        initializes, keeps its members; a kernel buffer of it is then refused where the two layouts differ.
        """
        if node.name in self.initialized or any(
            getattr(part, "attributes", None) for part in (node, *node.members)
        ):
            return
        members, offset, natural, align = [], 0, 0, 1
        for member in node.members:
            value = self.value(str(getattr(member, "vtype", "")).split("[")[0])
            counts = re.findall(r"\[\s*(\w+)\s*\]", str(getattr(member, "vtype", "")))
            if value is None or not all(count.isdigit() for count in counts):
                return
            scalar, lanes = value
            size = SCALAR_BYTES[scalar] * (4 if lanes == 3 else lanes)
            own = min(size, SCALAR_BYTES[scalar] * 4)
            offset, natural = -(-offset // size) * size, -(-natural // own) * own
            members += self.padding(node, len(members), offset - natural)
            members.append(member)
            offset += size * math.prod(map(int, counts))
            natural, align = offset, max(align, size)
        total = -(-offset // align) * align
        members += self.padding(node, len(members), total - offset)
        node.members[:] = members

    def padding(self, node, place, gap):
        """A member of ``gap`` bytes, when there is a gap that the target would not leave itself."""
        wide = any(
            self.wide(str(getattr(m, "vtype", "")).split("[")[0]) for m in node.members
        )
        if gap < 4 or gap % 4 or not wide:
            return []
        (record,) = _parsed(
            f"typedef struct {{ uint cgl_padding_{place}[{gap // 4}]; }} cgl_t;"
        )
        return record.members

    def rename_fields(self, node):
        if not _is_node(node):
            return
        for field in _TYPE_FIELDS:
            held = getattr(node, field, None)
            if isinstance(held, str):
                setattr(node, field, self.renamed(held))

    def function(self, node):
        self.result_type = str(node.return_type)
        self.scopes.append(dict(map(self._parameter, node.params)))
        for parameter in node.params:
            if isinstance(parameter, dict):
                parameter["type"] = self.renamed(parameter["type"])
            else:
                self.rename_fields(parameter)
        self.rename_fields(node)
        if getattr(node, "body", None) is not None:
            self.fields(node)
        self.scopes.pop()

    def fields(self, node):
        """Rewrite the statements that ``node`` holds. Two fields can share a list, so each is changed in place once."""
        for field in _BODY_FIELDS:
            held = getattr(node, field, None)
            if held is not None and not isinstance(held, str):
                setattr(node, field, self.body(held))
        for field in ("if_chain", "else_if_chain"):
            chain = getattr(node, field, None) or []
            for index, (condition, held) in enumerate(chain):
                chain[index] = (self.expression(condition)[0], self.body(held))
        for field in ("cases", "ordered_cases"):
            for case in getattr(node, field, None) or []:
                if id(case) not in self.rewritten:
                    self.rewritten[id(case)] = (case, case)
                    self.fields(case)

    def body(self, held):
        if id(held) in self.rewritten:
            return self.rewritten[id(held)][1]
        self.scopes.append({})
        if isinstance(held, list):
            held[:] = [made for item in held for made in self.statement(item)]
            result = held
        else:
            made = self.statement(held)
            result = made[0] if len(made) == 1 else made
        self.scopes.pop()
        self.rewritten[id(held)] = (held, result)
        return result

    def statement(self, node):
        """The statements that ``node`` becomes; kept, since the two lists of a ``case`` hold the same ones."""
        if not _is_node(node):
            return [node]
        if id(node) not in self.rewritten:
            self.rewritten[id(node)] = (node, self._statement(node))
        return self.rewritten[id(node)][1]

    def _statement(self, node):
        kind = node_kind(node)
        if kind == "VariableNode":
            self.declaration(node)
            return [node]
        if kind == "FunctionCallNode":
            memory = _MEMORY.fullmatch(str(node.name))
            if memory is not None and memory["way"] == "store":
                return self.store(node, memory)
        if kind == "UnaryOpNode" and str(node.op).startswith(("++", "--")):
            made = self.step(node)
            if made is not None:
                return [made]
        if kind == "ReturnNode":
            value, found = self.expression(node.value)
            node.value = self.converted(value, found, self.result_type)
            return [node]
        if kind in ("AssignmentNode", "FunctionCallNode", "UnaryOpNode"):
            return [self.expression(node)[0]]
        scoped = kind == "ForNode"
        if scoped:
            self.scopes.append({})
        for field in ("init", "condition", "update", "expression", "value"):
            held = getattr(node, field, None)
            if isinstance(held, list):
                held[:] = [made for item in held for made in self.statement(item)]
            elif field in ("init", "update") and _is_node(held):
                setattr(node, field, self.statement(held)[0])
            elif held is not None:
                setattr(node, field, self.expression(held)[0])
        self.fields(node)
        if scoped:
            self.scopes.pop()
        return [node]

    def declaration(self, node):
        declared = str(node.vtype)
        self.scopes[-1][node.name] = declared
        constant, self.constant = self.constant, self.constant or any(
            "const" in str(word) for word in getattr(node, "qualifiers", None) or []
        )
        node.vtype = self.renamed(declared)
        if getattr(node, "value", None) is not None:
            node.value = self.initial(node.value, declared)
        self.constant = constant

    def initial(self, value, declared):
        """The initializer ``value`` of a variable or element of type ``declared``."""
        wide = self.wide(declared)
        if isinstance(value, InitializerListNode):
            elements = value.elements or []
            if wide is not None:
                missing = wide[1] - len(elements)
                return self.construct(wide, [*elements, *["0"] * missing])[0]
            inner = self.element(declared)
            value.elements = [self.initial(item, inner) for item in elements]
            return value
        made, found = self.expression(value)
        return self.converted(made, found, declared)

    def step(self, node):
        """``v++`` and ``--v`` as statements."""
        target, found = self.expression(node.operand)
        wide = self.wide(found)
        if wide is None:
            node.operand = target
            return None
        key = "add" if node.op.startswith("++") else "sub"
        operands = [wide, (wide[0], 1)]
        form = "{0} + {1}" if key == "add" else "{0} - {1}"
        name = self.functions.componentwise(key, operands, wide, form)
        one = FunctionCallNode(name, [self.repeated(target), "1"])
        return AssignmentNode(target, one, "=")

    def repeated(self, expression):
        """A copy of the place ``expression``, to read it where it is also written."""
        gathered = getattr(expression, "wide_selection", None)
        if not _is_repeatable(gathered[0] if gathered else expression):
            raise OpenCLVectorComponentUnsupportedError(
                "an assignment to a vector of 8 or 16 components names it by an expression with side effects"
            )
        return copy.deepcopy(expression)

    def store(self, node, memory):
        """``vstore8(v, i, p)`` as stores of the quarters, from a variable that holds ``v``."""
        lanes = int(memory["lanes"])
        value, found = self.expression(node.args[0])
        wide = self.wide(found)
        others = [self.expression(argument)[0] for argument in node.args[1:]]
        if wide is None or not all(map(_is_repeatable, others)):
            self.refuse(f"'{node.name}'", wide or ("float", lanes))
        made = []
        if not isinstance(value, str):
            self.temporaries += 1
            name = f"cgl_stored_{self.temporaries}"
            while name in self.names:
                name += "_"
            (function,) = _parsed(
                f"void f() {{ {self.functions.spelled(*wide)} {name}; }}"
            )
            function.body[0].value = value
            made.append(function.body[0])
            value = name
        for quarter in range(lanes // 4):
            half = memory["half"] or ""
            name = f"vstore{half}4{memory['mode'] or ''}"
            part = self.path(value, lanes, quarter)
            index = self.quarter_index(others[0], lanes // 4, quarter)
            made.append(FunctionCallNode(name, [part, index, copy.deepcopy(others[1])]))
        return made

    @staticmethod
    def quarter_index(index, count, quarter):
        scaled = BinaryOpNode(copy.deepcopy(index), "*", str(count))
        return BinaryOpNode(scaled, "+", str(quarter)) if quarter else scaled

    @staticmethod
    def path(value, lanes, quarter):
        """Quarter ``quarter`` of a wide vector."""
        for name in component("", lanes, quarter * 4).strip(".").split(".")[:-1]:
            value = MemberAccessNode(value, name)
        return value

    # Expressions -----------------------------------------------------------------------------------------------
    def expression(self, node):
        """``(rewritten node, type)`` of an expression; the type is OpenCL C's, or ``None`` where it is not known."""
        if isinstance(node, str):
            if _NUMBER.fullmatch(node):
                return node, "float" if re.search(r"[.]|\d[fF]$", node) else "int"
            return node, self.declared(node)
        if isinstance(node, (list, tuple)):
            return type(node)(self.expression(item)[0] for item in node), None
        if not _is_node(node):
            return node, None
        handler = getattr(self, f"visit_{node_kind(node)}", None)
        if handler is not None:
            return handler(node)
        for field, held in list(vars(node).items()):
            if field not in _TYPE_FIELDS and (_is_node(held) or isinstance(held, list)):
                setattr(node, field, self.expression(held)[0])
        self.rename_fields(node)
        return node, None

    def converted(self, value, found, wanted):
        """``value`` of type ``found`` where ``wanted`` is expected: a number becomes every component of a vector."""
        wide, held = self.wide(wanted), self.value(found)
        if wide is None or (held is not None and held[1] > 1):
            return value
        return self.construct(wide, [value], known=[(wide[0], 1)])[0]

    def visit_VariableNode(self, node):
        if getattr(node, "vtype", None):
            self.declaration(node)
            return node, None
        return node, self.declared(node.name)

    def visit_IdentifierNode(self, node):
        return node, self.declared(node.name)

    def visit_InitializerListNode(self, node):
        node.elements = [self.expression(item)[0] for item in node.elements or []]
        return node, None

    def visit_ArrayAccessNode(self, node):
        node.array, found = self.expression(node.array)
        node.index = self.expression(node.index)[0]
        wide = self.wide(found)
        if wide is not None:
            # ``v[i]`` of a vector, which Clang's OpenCL C has.
            read = FunctionCallNode(
                self.functions.subscript(*wide), [node.array, node.index]
            )
            read.wide_subscript = wide
            return read, wide[0]
        return node, self.element(found)

    def refuse_subscript(self, node):
        """Refuse to change a component that a variable selects."""
        if getattr(node, "wide_subscript", False):
            self.refuse("a write to a component by its index", node.wide_subscript)

    def visit_MemberAccessNode(self, node):
        node.object, found = self.expression(node.object)
        if getattr(node, "is_pointer", False):
            found = self.element(found)
        value = self.value(found)
        if value is None or value[1] == 1:
            members = self.records.get(self.resolved(found), {})
            return node, members.get(node.member)
        scalar, lanes = value
        indices = selected_components(node.member, lanes)
        if indices is None:
            return node, None
        selected = scalar if len(indices) == 1 else f"{scalar}{len(indices)}"
        if lanes <= 4:
            if len(indices) > 4:
                self.refuse(f"the selection '.{node.member}'", (scalar, len(indices)))
            return node, selected
        path = self.selection_path(lanes, indices)
        if path is None:
            name = self.functions.selection(scalar, lanes, indices)
            place = node.object
            if getattr(node, "is_pointer", False):
                place = UnaryOpNode("*", place)
            made = FunctionCallNode(name, [place])
            made.wide_selection = (place, found, indices)
            return made, selected
        place, pointer = node.object, getattr(node, "is_pointer", False)
        for name in path:
            place = MemberAccessNode(place, name, pointer)
            pointer = False
        return place, selected

    @staticmethod
    def selection_path(lanes, indices):
        """The members that lead to ``indices``, when they are a half or lie in one quarter."""
        for count, start in ((lanes // 2, 0), (lanes // 2, lanes // 2)):
            if indices == list(range(start, start + count)):
                return ["hi" if start else "lo"]
        paths = [
            component("", lanes, index).strip(".").split(".")
            for index in indices
            if index is not None
        ]
        if len(paths) != len(indices) or any(p[:-1] != paths[0][:-1] for p in paths):
            return None
        letters = "".join(path[-1] for path in paths)
        if len(indices) > 4:
            return None
        return paths[0][:-1] + ([] if letters == "xyzw" else [letters])

    def visit_UnaryOpNode(self, node):
        node.operand, found = self.expression(node.operand)
        if node.op == "&" or node.op[:2] in ("++", "--"):
            self.refuse_subscript(node.operand)
        if node.op == "&":
            return node, f"{found} *" if found else None
        if node.op == "*":
            return node, self.element(found)
        wide = self.wide(found)
        if wide is None:
            return node, found if node.op in ("-", "+", "~") else "int"
        if node.op == "+":
            return node.operand, found
        if node.op not in _UNARY:
            self.refuse(f"'{node.op[:2]}' inside an expression", wide)
        result = self.truth(wide) if node.op == "!" else wide
        name = self.functions.componentwise(
            _UNARY[node.op], [wide], result, node.op + "{0}"
        )
        return FunctionCallNode(name, [node.operand]), self.text(result)

    @staticmethod
    def truth(value):
        """The type of a comparison's result: signed integers as wide as the operands."""
        return _SIGNED[SCALAR_BYTES[value[0]]], value[1]

    @staticmethod
    def text(value):
        return value[0] if value[1] == 1 else f"{value[0]}{value[1]}"

    def visit_BinaryOpNode(self, node):
        node.left, left = self.expression(node.left)
        node.right, right = self.expression(node.right)
        if node.op == ",":
            return node, right
        made = self.operation(node.op, (node.left, left), (node.right, right))
        if made is not None:
            return made
        if node.op in _RELATIONS:
            values = [self.value(found) for found in (left, right)]
            vector = next((v for v in values if v is not None and v[1] > 1), None)
            return node, self.text(self.truth(vector)) if vector else "int"
        values = [self.value(left), self.value(right)]
        if None in values:
            # Pointer arithmetic keeps the pointer's type.
            pointer = next((t for t in (left, right) if t and self.element(t)), None)
            return node, pointer
        vector = next((v for v in values if v[1] > 1), None)
        if vector is None:
            floating = [v for v in values if v[0] in ("half", "float", "double")]
            vector = max(
                floating or values,
                key=lambda v: (SCALAR_BYTES[v[0]], v[0].startswith("u")),
            )
        return node, self.text(vector)

    def operation(self, operator, left, right):
        """The call for an operator with a wide operand, as ``(node, type)``, or ``None``."""
        values = [self.wide(left[1]), self.wide(right[1])]
        wide = values[0] or values[1]
        if wide is None:
            return None
        key = _OPERATORS.get(operator) or _RELATIONS.get(operator)
        if key is None:
            self.refuse(f"'{operator}'", wide)
        shift = operator in ("<<", ">>")
        operands = [
            value or (((self.value(found) or wide)[0], 1) if shift else (wide[0], 1))
            for value, (_node, found) in zip(values, (left, right))
        ]
        result = self.truth(wide) if operator in _RELATIONS else wide
        # A number in a comparison is spread first, since some targets compare vectors with vectors only.
        form = " ".join(
            (
                "{%d}" % place
                if value[1] > 1 or operator not in _RELATIONS
                else f"({wide[0]}4)({{{place}}})"
            )
            for place, value in enumerate(operands)
        ).replace(" ", f" {operator} ")
        name = self.functions.componentwise(key, operands, result, form)
        return FunctionCallNode(name, [left[0], right[0]]), self.text(result)

    def visit_AssignmentNode(self, node):
        node.left, left = self.expression(node.left)
        self.refuse_subscript(node.left)
        node.right, right = self.expression(node.right)
        operator = str(node.operator)[:-1]
        gathered = getattr(node.left, "wide_selection", None)
        if gathered is not None:
            place, found, indices = gathered
            scalar, lanes = self.value(found)
            if None in indices or len(set(indices)) != len(indices):
                self.refuse(
                    "an assignment to a component selected twice", (scalar, lanes)
                )
            value = node.right
            if operator:
                value = self.combined(node, operator, left, right)
            elif (self.value(right) or (scalar, 1))[1] == 1 and len(indices) > 1:
                value = self.spread(scalar, len(indices), value)
            name = self.functions.replacement(scalar, lanes, indices)
            node.left, node.operator = place, "="
            node.right = FunctionCallNode(name, [self.repeated(place), value])
            return node, found
        if self.wide(left) is None:
            return node, left
        if operator:
            node.right = self.combined(node, operator, left, right)
            node.operator = "="
        else:
            node.right = self.converted(node.right, right, left)
        return node, left

    def combined(self, node, operator, left, right):
        """The value of ``left operator right`` for a compound assignment."""
        read = self.repeated(node.left)
        made = self.operation(operator, (read, left), (node.right, right))
        return made[0] if made else BinaryOpNode(read, operator, node.right)

    def spread(self, scalar, count, value):
        if count > 4:
            return self.construct((scalar, count), [value], known=[(scalar, 1)])[0]
        return FunctionCallNode(f"{scalar}{count}", [value])

    def visit_TernaryOpNode(self, node):
        condition, tested = self.expression(node.condition)
        chosen, first = self.expression(node.true_expr)
        other, second = self.expression(node.false_expr)
        node.condition, node.true_expr, node.false_expr = condition, chosen, other
        wide = self.wide(first) or self.wide(second)
        if wide is None:
            return node, first or second
        text = self.text(wide)
        chosen = self.converted(chosen, first, text)
        other = self.converted(other, second, text)
        mask = self.wide(tested)
        if mask is not None:
            # The highest bit of each component of the condition chooses.
            operands, form = [mask, wide, wide], "select({2}, {1}, {0})"
        else:
            operands, form = [("bool", 1), wide, wide], "({0} ? {1} : {2})"
            if getattr(condition, "op", None) not in {*_RELATIONS, "!"}:
                condition = BinaryOpNode(condition, "!=", "0")
        name = self.functions.componentwise("choose", operands, wide, form)
        return FunctionCallNode(name, [condition, chosen, other]), text

    def visit_CastNode(self, node):
        node.expression, found = self.expression(node.expression)
        target = str(node.target_type)
        wide = self.wide(target)
        if wide is None:
            node.target_type = self.renamed(target)
            return node, target
        if self.wide(found) == wide:
            return node.expression, found
        return self.construct(wide, [node.expression], known=[self.value(found)])

    def construct(self, wide, arguments, known=None):
        """The vector ``(float8)(...)`` of ``arguments``, whose types are ``known`` or worked out here."""
        scalar, lanes = wide
        if known is None:
            pairs = [self.expression(argument) for argument in arguments]
            arguments = [made for made, _found in pairs]
            known = [self.value(found) for _made, found in pairs]
        counts = [1 if value is None else value[1] for value in known]
        if counts != [1] and sum(counts) != lanes:
            self.refuse(f"a constructor with {sum(counts)} components", wide)
        if counts == [lanes]:
            return arguments[0], self.text(wide)
        if self.constant and all(count == 1 for count in counts):
            values = arguments * lanes if counts == [1] else arguments
            self.functions.spelled(scalar, lanes)
            return self.nested(scalar, values), self.text(wide)
        name = self.functions.make(scalar, lanes, counts)
        return FunctionCallNode(name, list(arguments)), self.text(wide)

    def nested(self, scalar, values):
        """The constant structure of ``values``, as brace lists around vectors of 4."""
        if len(values) == 4:
            return FunctionCallNode(f"{scalar}4", [copy.deepcopy(v) for v in values])
        middle = len(values) // 2
        return InitializerListNode(
            [self.nested(scalar, values[:middle]), self.nested(scalar, values[middle:])]
        )

    def visit_FunctionCallNode(self, node):
        name = node.name if isinstance(node.name, str) else ""
        if name == "sizeof":
            return self.size(node), "ulong"
        if name in self.signatures:
            result, wanted = self.signatures[name]
            pairs = [self.expression(argument) for argument in node.args or []]
            node.args = [
                self.converted(
                    made, found, wanted[place] if place < len(wanted) else None
                )
                for place, (made, found) in enumerate(pairs)
            ]
            return node, result
        own = self.value(name)
        if own is not None and own[1] > 4:
            return self.construct(own, node.args or [])
        memory = _MEMORY.fullmatch(name)
        pairs = [self.expression(argument) for argument in node.args or []]
        node.args = [made for made, _found in pairs]
        if own is not None:
            return node, self.text(own)
        if memory is not None:
            return self.load(node, memory, pairs)
        values = [self.value(found) for _made, found in pairs]
        wide = next((v for v in values if v is not None and v[1] > 4), None)
        cast = _CAST.fullmatch(name)
        if wide is None and (cast is None or int(cast["lanes"] or 1) <= 4):
            return node, self.narrow_result(name, values)
        if cast is not None:
            target = cast["scalar"], int(cast["lanes"] or 1)
            helper = values[0] and self.functions.bitcast(target, values[0])
            if not helper:
                self.refuse(f"'{name}'", wide or target)
            return FunctionCallNode(helper, node.args), self.text(target)
        return self.wide_call(node, name, values, wide)

    def size(self, node):
        """``sizeof`` of a wide vector, by its type's name or a value, as a number."""
        operand = node.args[0] if len(node.args or []) == 1 else None
        if isinstance(operand, str):
            text = self.declared(operand) or operand
        else:
            text = self.expression(copy.deepcopy(operand))[1]
        wide = self.wide(text)
        return str(SCALAR_BYTES[wide[0]] * wide[1]) if wide else node

    def wide_call(self, node, name, values, wide):
        """A built-in function with a wide argument."""
        conversion = _CONVERSION.fullmatch(name)
        if conversion is not None and int(conversion["lanes"]) == wide[1]:
            result = conversion["scalar"], wide[1]
            mode = conversion["mode"] or ""
            form = f"convert_{result[0]}4{mode}({{0}})"
            key = f"convert_{result[0]}{mode}"
        elif name in ("any", "all"):
            joined = "||" if name == "any" else "&&"
            helper = self.functions.reduction(name, *wide, joined)
            return FunctionCallNode(helper, node.args), "int"
        elif name in _WRITING_CALLS and values[:-1] == [wide] * (len(values) - 1):
            written = _WRITING_CALLS[name] or wide[0], wide[1]
            helper = self.functions.writing(name, values[:-1], written)
            return FunctionCallNode(helper, node.args), self.text(wide)
        elif name in _RELATIONAL_CALLS or name in _COMPONENTWISE or name == "ilogb":
            result = values[0] if values[0] and values[0][1] == wide[1] else wide
            if name in _RELATIONAL_CALLS:
                result = self.truth(wide)
            elif name == "ilogb":
                result = "int", wide[1]
            elif name in ("abs", "abs_diff") and result[0] in _SIGNED.values():
                result = f"u{result[0]}", wide[1]
            form = f"{name}({', '.join(f'{{{i}}}' for i in range(len(values)))})"
            key = name
        else:
            self.refuse(f"'{name}'", wide)
        operands = [value or (wide[0], 1) for value in values]
        # A number among the operands of a floating-point function has the vector's component type.
        operands = [
            (
                (wide[0], 1)
                if n == 1 and name in ("clamp", "fmax", "fmin", "max", "min", "mix")
                else (s, n)
            )
            for s, n in operands
        ]
        helper = self.functions.componentwise(key, operands, result, form)
        return FunctionCallNode(helper, node.args), self.text(result)

    @staticmethod
    def narrow_result(name, values):
        """The type of a call without wide operands, where another operand's lanes depend on it."""
        match = re.fullmatch(rf"(?:convert_|as_)?({_SCALARS})(2|3|4)?(?:_\w+)?", name)
        if match is not None:
            return match[1] + (match[2] or "")
        loaded = re.fullmatch(r"vload(?:a?_half)?([234])", name)
        if loaded is not None:
            return f"float{loaded[1]}" if "half" in name else None
        if name in ("dot", "length", "distance", "fast_length", "fast_distance"):
            return values[0][0] if values and values[0] else None
        vectors = [value for value in values if value is not None]
        if not vectors or name.startswith(("get_", "read_", "atom")):
            return None
        scalar, lanes = max(vectors, key=lambda value: value[1])
        return scalar if lanes == 1 else f"{scalar}{lanes}"

    def load(self, node, memory, pairs):
        """``vload8(i, p)`` as loads of vectors of 4."""
        lanes = int(memory["lanes"])
        held = self.value(self.element(pairs[1][1])) if len(pairs) == 2 else None
        if memory["way"] != "load" or not all(map(_is_repeatable, node.args)):
            self.refuse(f"'{node.name}'", ("float", lanes))
        if memory["half"]:
            held = "float", 1
        if held is None:
            self.refuse(
                f"'{node.name}' from a pointer of unknown type", ("float", lanes)
            )
        name = f"vload{memory['half'] or ''}4"
        quarters = [
            FunctionCallNode(
                name,
                [
                    self.quarter_index(node.args[0], lanes // 4, quarter),
                    copy.deepcopy(node.args[1]),
                ],
            )
            for quarter in range(lanes // 4)
        ]
        helper = self.functions.make(held[0], lanes, [4] * (lanes // 4))
        return FunctionCallNode(helper, quarters), f"{held[0]}{lanes}"
