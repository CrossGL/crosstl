"""HLSL texels of writable textures that are assigned inside expressions or passed to ``out`` parameters.

``x = t[p] = v``, ``t[p]++`` and ``f(t[p])`` with ``void f(inout float4 a)`` treat a texel like a variable. CrossGL reads
and writes texels with ``imageLoad`` and ``imageStore``, so the importer calls a function that loads the texel into a
variable, changes that, and stores it. The coordinate is an argument of that function, which evaluates it once.
"""

from __future__ import annotations

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    ReturnNode,
    VariableNode,
)

__all__ = ["HLSLTexelValueMixin"]

_COORDINATES = {
    "Buffer": "uint",
    "Texture1D": "uint",
    "Texture1DArray": "uint2",
    "Texture2D": "uint2",
    "Texture2DArray": "uint3",
    "Texture3D": "uint3",
}

# The variable that holds the texel inside a function.
_NEW = VariableNode(None, "texel_new")


class HLSLTexelValueMixin:
    """Members of ``HLSLToCrossGLConverter`` for texels that are used as variables."""

    def texel_variable_access(self, expr):
        """``(access, component)`` when ``expr`` names a writable texel or components of it, else ``None``."""
        if self.suppress_storage_image_index_lowering:
            return None
        if self.is_storage_image_texel_access(expr):
            return expr, ""
        return self.storage_image_component_assignment_access(expr)

    def texel_assignment_expression(self, node, is_main=False):
        """The value of ``texel op= value`` inside an expression, or ``None`` for other assignments."""
        texel = self.texel_variable_access(node.left)
        if texel is None:
            return None
        value = VariableNode(self.expression_value_raw_type(node.right), "texel_value")
        texel_type = self._texel_type(*texel)
        if node.operator == "=":
            start = value
            if value.vtype != texel_type:
                start = CastNode(texel_type, value)
            body = []
        else:
            start = None
            body = [AssignmentNode(_NEW, value, node.operator)]
        return self._texel_call(
            "texel_assign", texel, [value], [node.right], body, _NEW, start
        )

    def texel_step_expression(self, node, is_main=False):
        """The value of ``texel++`` or ``--texel`` inside an expression, or ``None`` for other operators."""
        operator = self.binary_operator_text(node.op)
        texel = (
            self.texel_variable_access(node.operand)
            if operator in {"++", "--"}
            else None
        )
        if texel is None:
            return None
        body = [AssignmentNode(_NEW, 1, f"{operator[0]}=")]
        if not getattr(node, "is_postfix", False):
            return self._texel_call("texel_step", texel, [], [], body, _NEW)
        old = VariableNode(self._texel_type(*texel), "texel_old", value=_NEW)
        return self._texel_call("texel_step", texel, [], [], [old, *body], old)

    def texel_statement(self, node):
        """``texel++;`` as the assignment ``texel += 1;``, or ``None`` for other statements."""
        operator = self.binary_operator_text(node.op)
        if (
            operator not in {"++", "--"}
            or self.texel_variable_access(node.operand) is None
        ):
            return None
        return AssignmentNode(node.operand, 1, f"{operator[0]}=")

    def texel_statement_call(self, node):
        """``t[i++] += v;`` as a call that evaluates the coordinate once, or ``None`` for other assignments."""
        texel = self.texel_variable_access(node.left)
        if texel is None or self.expression_is_side_effect_free(texel[0].index):
            return None
        if node.operator == "=" and not texel[1]:
            return None
        return self.texel_assignment_expression(node)

    def _texel_type(self, access, component):
        """The HLSL type of a texel, or of the named components of it."""
        element = self.normalize_resource_component_type(
            self.storage_image_component_type(access)
        )
        count = self.storage_image_component_count(element)
        if count is None:
            return None
        if not component:
            return element
        scalar = element[: -len(str(count))] if count > 1 else element
        return f"{scalar}{len(component)}" if len(component) > 1 else scalar

    def _texel_parameters(self, access, suffix=""):
        """The parameters and arguments that reach the texel ``access``, and the access inside the function."""
        kind = self.raw_type_base(self.expression_raw_type(access.array))
        for prefix in ("RasterizerOrdered", "RW"):
            kind = kind[len(prefix) :] if kind.startswith(prefix) else kind
        coordinate = _COORDINATES.get(kind)
        indices, image = [], access.array
        while isinstance(image, ArrayAccessNode):
            indices.insert(0, image.index)
            image = image.array
        name = image if isinstance(image, str) else getattr(image, "name", None)
        if coordinate is None or not isinstance(image, (str, VariableNode)):
            return None
        parameters, arguments = [], []
        function = getattr(self, "current_source_function", None)
        inside = image
        if any(param.name == name for param in getattr(function, "params", [])):
            if indices:
                return None
            inside = VariableNode(
                self.expression_raw_type(image), f"texel_image{suffix}"
            )
            parameters.append(inside)
            arguments.append(image)
        elif name not in self.global_variable_types:
            return None
        for number, index in enumerate(indices):
            parameters.append(
                VariableNode("uint", f"texel_image_index{suffix}{number}")
            )
            arguments.append(CastNode("uint", index))
            inside = ArrayAccessNode(inside, parameters[-1])
        parameters.append(VariableNode(coordinate, f"texel_position{suffix}"))
        own_type = self.expression_value_raw_type(access.index)
        arguments.append(
            access.index
            if own_type == coordinate
            else CastNode(coordinate, access.index)
        )
        return parameters, arguments, ArrayAccessNode(inside, parameters[-1])

    def _texel_call(self, name, texel, parameters, arguments, body, result, start=None):
        """A call of the function that runs ``body`` on a variable that holds ``texel``, or ``start``, and stores it."""
        access, component = texel
        texel_type = self._texel_type(access, component)
        reached = self._texel_parameters(access)
        if texel_type is None or reached is None:
            return None
        if any(parameter.vtype is None for parameter in parameters):
            return None
        own_parameters, own_arguments, inside = reached
        if component:
            inside = MemberAccessNode(inside, component)
        new = VariableNode(
            texel_type, _NEW.name, value=inside if start is None else start
        )
        function = FunctionNode(
            texel_type,
            name,
            [*own_parameters, *parameters],
            [new, *body, AssignmentNode(inside, _NEW, "="), ReturnNode(result.name)],
            semantic=None,
        )
        return self._call_texel_function(function, [*own_arguments, *arguments])

    def texel_out_argument_call(self, name, arguments, is_main=False):
        """The call of ``name`` when a texel is the argument of an ``out`` parameter, else ``None``."""
        texels = {
            index: texel
            for index, argument in enumerate(arguments)
            if (texel := self.texel_variable_access(argument)) is not None
        }
        if not texels:
            return None
        candidates = [
            function
            for function in getattr(self, "source_functions", {}).get(name, [])
            if len(function.params) == len(arguments)
        ]
        directions = {
            tuple(self._parameter_direction(param) for param in function.params)
            for function in candidates
        }
        if len(directions) != 1:
            return None
        [directions] = directions
        texels = {index: texel for index, texel in texels.items() if directions[index]}
        if not texels:
            return None
        results = {str(function.return_type) for function in candidates}
        if len(results) != 1:
            return None
        parameters, own_arguments, before, values, after = [], [], [], [], []
        for index, argument in enumerate(arguments):
            if index not in texels:
                param = candidates[0].params[index]
                own_type = (
                    param.vtype
                    if len(candidates) == 1
                    else self.expression_value_raw_type(argument)
                )
                if own_type is None or getattr(param, "array_sizes", None):
                    return None
                passed = VariableNode(own_type, f"texel_argument{index}")
                passed.qualifiers = list(param.qualifiers or [])
                parameters.append(passed)
                own_arguments.append(argument)
                values.append(passed)
                continue
            access, component = texels[index]
            texel_type = self._texel_type(access, component)
            reached = self._texel_parameters(access, str(index))
            if texel_type is None or reached is None:
                return None
            parameters.extend(reached[0])
            own_arguments.extend(reached[1])
            inside = reached[2]
            if component:
                inside = MemberAccessNode(inside, component)
            variable = VariableNode(texel_type, f"texel_new{index}")
            if directions[index] == "inout":
                variable.value = inside
            before.append(variable)
            values.append(variable)
            after.append(AssignmentNode(inside, variable, "="))
        [result] = results
        call = FunctionCallNode(name, values)
        if result != "void":
            call = VariableNode(result, "texel_result", value=call)
            after.append(ReturnNode(call))
        function = FunctionNode(
            result,
            f"{name}_texels",
            parameters,
            [*before, call, *after],
            semantic=None,
        )
        return self._call_texel_function(function, own_arguments)

    def _call_texel_function(self, function, arguments):
        """Call ``function``, which is written at the end of the program, with the ``arguments`` of the caller."""
        functions = self.__dict__.setdefault("texel_functions", {})
        key = repr(
            (function.name, function.return_type, function.params, function.body)
        )
        if key not in functions:
            base = name = function.name
            taken = {known.name for known in functions.values()}
            number = 1
            while (
                name in taken
                or name in self.source_function_names
                or name in self.integer_helper_reserved_names
            ):
                number += 1
                name = f"{base}_{number}"
            function.name = name
            functions[key] = function
        function = functions[key]
        rendered = [self._texel_argument(argument) for argument in arguments]
        return (
            f"{self.render_function_identifier(function.name)}({', '.join(rendered)})"
        )

    def _texel_argument(self, argument):
        if isinstance(argument, (str, VariableNode)) and self.is_rw_texture_type(
            self.expression_raw_type(argument)
        ):
            return self.generate_without_storage_index_lowering(argument)
        return self.generate_expression(argument)

    def generate_texel_functions(self):
        """The functions that the calls of the whole program need."""
        code, written = "", 0
        while written < len(
            functions := list(self.__dict__.get("texel_functions", {}).values())
        ):
            code += self.generate_function(functions[written])
            written += 1
        self.__dict__.pop("texel_functions", None)
        return code
