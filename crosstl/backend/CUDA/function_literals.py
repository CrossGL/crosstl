"""Function names in CUDA and HIP expressions before specialization or extraction."""

import json

from ..common_ast import ArrayAccessNode, CastNode, FunctionCallNode
from .array_extents import fold_integer_constant
from .function_templates import _split_top_level


class FunctionNameLiteral(str):
    """A C++ function's const char array. Keep the ordinary string spelling for diagnostic calls."""

    @property
    def data(self):
        return json.loads(self).encode() + b"\0"

    def element(self, converter, index):
        data = self.data
        value = fold_integer_constant(index, converter.integer_constants)
        if value is None or not 0 <= value[0] < len(data):
            return converter.refuse_import(
                f"function name {self} requires an in-bounds constant subscript", "0"
            )
        return converter.visit(CastNode("char", str(data[value[0]])))


def sizeof_expression(operand):
    """sizeof a function name counts the terminator and sizeof a character need not read it."""
    if isinstance(operand, FunctionNameLiteral):
        return CastNode("size_t", str(len(operand.data)))
    if isinstance(operand, ArrayAccessNode) and isinstance(
        operand.array, FunctionNameLiteral
    ):
        return CastNode("size_t", "1")
    return FunctionCallNode("sizeof", [operand])


class FunctionLiteralMixin:
    """The C++ function whose body is being parsed, including nested lambdas."""

    source_function_name = None
    source_type_names = None

    def constructor_name(self, name):
        """A constructor is named after its class even when the importer moved or renamed it."""
        prefix = "~" if name.startswith("~") else ""
        record = name.removeprefix("~")
        while record in self.source_type_names:
            record = self.source_type_names[record]
        return prefix + record

    def parse_in_function(self, name, parse):
        previous = self.source_function_name
        self.source_function_name = name
        try:
            return parse()
        finally:
            self.source_function_name = previous

    def function_name_literal(self):
        """Both __func__ and __FUNCTION__ name the source function, without its signature."""
        name = self.source_function_name
        if not name.startswith("operator "):
            # A scope in a template argument does not qualify the function.
            name = _split_top_level(name, ":")[-1]
            base = name.partition("<")[0].rstrip()
            if base != "operator":
                name = base
        return FunctionNameLiteral(json.dumps(name))
