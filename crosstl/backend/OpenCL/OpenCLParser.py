"""OpenCL parser for converting OpenCL C tokens to AST."""

import re
import sys

from crosstl.backend.HIP.HipAst import (
    ForNode,
    FunctionCallNode,
    FunctionNode,
    KernelNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from crosstl.backend.HIP.HipParser import HipParser
from crosstl.backend.HIP.parsing.value_names import with_own_scope
from crosstl.translator.refusals import OpenCLSyntaxError

from .OpenCLAst import (
    OpenCLBlockLiteralNode,
    OpenCLMacroBlockNode,
    OpenCLProgramNode,
    OpenCLStatementExpressionNode,
)
from .OpenCLLexer import OpenCLLexer


class OpenCLParser(HipParser):
    """Parse OpenCL C tokens into the OpenCL backend AST."""

    syntax_error = OpenCLSyntaxError
    MEMBER_NAME_TOKENS = {*HipParser.MEMBER_NAME_TOKENS, "TYPENAME"}
    DECLARATOR_NAME_TOKENS = {
        *HipParser.DECLARATOR_NAME_TOKENS,
        *HipParser.ATOMIC_FUNCTION_TOKENS,
        *HipParser.VECTOR_TYPE_TOKENS,
        "SIZE_T",
        "SYNCTHREADS",
        "SYNCWARP",
        "TYPENAME",
    }
    FUNCTION_NAME_TOKENS = {
        *HipParser.FUNCTION_NAME_TOKENS,
        "SYNCTHREADS",
        "SYNCWARP",
        "TYPENAME",
    }
    CONTEXTUAL_IDENTIFIER_TOKENS = {
        *HipParser.CONTEXTUAL_IDENTIFIER_TOKENS,
        "TYPENAME",
    }
    FUNCTION_DECLARATION_SPECIFIER_TOKENS = {
        *HipParser.FUNCTION_DECLARATION_SPECIFIER_TOKENS,
        "__GLOBAL__",
    }
    OPENCL_POST_RETURN_FUNCTION_SPECIFIER_TOKENS = {"__GLOBAL__", "INLINE"}
    IDENTIFIER_FUNCTION_SPECIFIER_VALUES = {
        *HipParser.IDENTIFIER_FUNCTION_SPECIFIER_VALUES,
        "__inline",
        "__inline__",
        "_CL_ALWAYSINLINE",
        "_CL_NOINLINE",
        "_CLC_CONST",
        "_CLC_DECL",
        "_CLC_DEF",
        "_CLC_INLINE",
        "_CLC_OVERLOAD",
        "_CL_OPTNONE",
        "_CL_OVERLOADABLE",
        "_CL_READNONE",
        "DECLSPEC",
        "INLINE_FUNC",
        "KERNEL_FA",
        "KERNEL_FQ",
        "OPENCL_KERNEL",
    }
    KERNEL_FUNCTION_SPECIFIER_VALUES = {
        "kernel",
        "__kernel",
        "KERNEL_FQ",
        "OPENCL_KERNEL",
    }
    DECLARATION_QUALIFIER_TOKENS = {
        *HipParser.DECLARATION_QUALIFIER_TOKENS,
        "__DEVICE__",
        "__SHARED__",
        "__CONSTANT__",
        "__MANAGED__",
        "__GENERIC__",
    }
    TYPE_QUALIFIER_TOKENS = {
        *HipParser.TYPE_QUALIFIER_TOKENS,
        "__DEVICE__",
        "__SHARED__",
        "__CONSTANT__",
        "__MANAGED__",
        "__GENERIC__",
        "READ_ONLY",
        "WRITE_ONLY",
        "READ_WRITE",
    }
    POSTFIX_TYPE_QUALIFIER_TOKENS = {
        *HipParser.POSTFIX_TYPE_QUALIFIER_TOKENS,
        "VOLATILE",
        "__DEVICE__",
        "__SHARED__",
        "__CONSTANT__",
        "__MANAGED__",
        "__GENERIC__",
        "READ_ONLY",
        "WRITE_ONLY",
        "READ_WRITE",
    }
    TYPE_ATTRIBUTE_IDENTIFIERS = {
        *HipParser.TYPE_ATTRIBUTE_IDENTIFIERS,
        "__attribute__",
    }
    ATOMIC_FUNCTION_NAMES = {
        *HipParser.ATOMIC_FUNCTION_NAMES,
        "atomic_add",
        "atomic_sub",
        "atomic_xchg",
        "atomic_inc",
        "atomic_dec",
        "atomic_cmpxchg",
        "atomic_min",
        "atomic_max",
        "atomic_and",
        "atomic_or",
        "atomic_xor",
        "atomic_fetch_add",
        "atomic_fetch_sub",
        "atomic_fetch_min",
        "atomic_fetch_max",
        "atomic_fetch_and",
        "atomic_fetch_or",
        "atomic_fetch_xor",
        "atomic_fetch_add_explicit",
        "atomic_fetch_sub_explicit",
        "atomic_fetch_min_explicit",
        "atomic_fetch_max_explicit",
        "atomic_fetch_and_explicit",
        "atomic_fetch_or_explicit",
        "atomic_fetch_xor_explicit",
        "atomic_exchange",
        "atomic_exchange_explicit",
        "atomic_compare_exchange_strong",
        "atomic_compare_exchange_weak",
        "atomic_compare_exchange_strong_explicit",
        "atomic_compare_exchange_weak_explicit",
    }
    PACK_EXPANSION_FUNCTION_NAME = "__opencl_pack_expand__"
    OPENCL_IDENTIFIER_TYPE_NAMES = {
        "char",
        "uchar",
        "ushort",
        "uint",
        "ulong",
        "intptr_t",
        "uintptr_t",
        "ptrdiff_t",
        "size_t",
        "half",
        "dim_t",
        "sampler_t",
        "event_t",
        "clk_event_t",
        "image1d_t",
        "image1d_array_t",
        "image1d_buffer_t",
        "image2d_t",
        "image2d_array_t",
        "image2d_depth_t",
        "image2d_array_depth_t",
        "image2d_msaa_t",
        "image2d_array_msaa_t",
        "image2d_msaa_depth_t",
        "image2d_array_msaa_depth_t",
        "image3d_t",
    }
    OPENCL_VECTOR_CONSTRUCTOR_QUALIFIERS = {
        "const",
        "volatile",
        "__restrict__",
        "restrict",
        "__global__",
        "__shared__",
        "__local",
        "__local__",
        "__constant",
        "__constant__",
        "__private",
        "__private__",
        "global",
        "local",
        "constant",
        "private",
    }
    NON_CAST_FOLLOW_TOKENS = {
        "ASSIGN",
        "PLUS_ASSIGN",
        "MINUS_ASSIGN",
        "MULTIPLY_ASSIGN",
        "DIVIDE_ASSIGN",
        "STAR_ASSIGN",
        "SLASH_ASSIGN",
        "PERCENT_ASSIGN",
        "AND_ASSIGN",
        "OR_ASSIGN",
        "XOR_ASSIGN",
        "LSHIFT_ASSIGN",
        "RSHIFT_ASSIGN",
        "LT",
        "LE",
        "GT",
        "GE",
        "EQ",
        "NE",
        "AND",
        "OR",
        "LOGICAL_AND",
        "LOGICAL_OR",
        "LSHIFT",
        "RSHIFT",
        "PIPE",
        "XOR",
        "QUESTION",
        "COLON",
        "COMMA",
        "RPAREN",
        "RBRACKET",
        "RBRACE",
        "SEMICOLON",
    }

    def __init__(self, tokens, file_path=None, source=None):
        super().__init__(tokens, file_path=file_path, source=source)
        self.opencl_type_alias_targets = {}

    def reject_disallowed_local_memory_space(self, qualifiers, name):
        """Keep OpenCL ``__constant`` locals: it names an address space, so ``__constant float *p`` is a valid local."""

    def parse(self):
        previous_recursion_limit = sys.getrecursionlimit()
        if len(self.tokens) > previous_recursion_limit:
            sys.setrecursionlimit(
                min(50000, max(previous_recursion_limit, len(self.tokens) * 10))
            )

        statements = []

        try:
            while self.current_token:
                if self.match("NEWLINE", "SEMICOLON"):
                    self.advance()
                    continue

                stmt = self.parse_statement()
                if stmt:
                    if isinstance(stmt, list):
                        statements.extend(stmt)
                    else:
                        statements.append(stmt)
        finally:
            if sys.getrecursionlimit() != previous_recursion_limit:
                sys.setrecursionlimit(previous_recursion_limit)

        return OpenCLProgramNode(statements)

    def skip_cpp_attributes_at_pos(self, index):
        while index < len(self.tokens):
            old_index = index
            index = super().skip_cpp_attributes_at_pos(index)
            index = self.skip_type_attribute_prefixes_at_pos(index)
            if index == old_index:
                break
        return index

    def skip_parameter_attributes(self):
        old_pos = None
        while self.current_token and self.pos != old_pos:
            old_pos = self.pos
            self.skip_cpp_attributes()
            self.parse_type_attribute_prefixes()

    def is_opaque_parameter_pack_macro(self):
        return bool(
            self.current_token
            and self.current_token.type == "IDENTIFIER"
            and self.current_token.value.startswith("KERN_ATTR_")
            and self.peek()
            and self.peek().type == "LPAREN"
        )

    def skip_opaque_parameter_pack_macro(self):
        self.advance()
        self.skip_newlines()
        if self.match("LPAREN"):
            self.skip_balanced_parentheses()

    def parse_parameter_list(self):
        params = []
        previous_base_type = None

        self.skip_newlines()
        if self.match("RPAREN"):
            return params
        if self.match("VOID") and self.peek() and self.peek().type == "RPAREN":
            self.advance()
            return params

        while True:
            self.skip_newlines()
            if self.match("RPAREN"):
                break

            if self.is_opaque_parameter_pack_macro():
                self.skip_opaque_parameter_pack_macro()
                self.skip_newlines()
                if self.match("COMMA"):
                    self.advance()
                    self.skip_newlines()
                    continue
                break

            self.skip_parameter_attributes()
            if previous_base_type and self.is_parameter_declarator_continuation():
                param_type = self.parse_declarator_prefix(previous_base_type)
            else:
                param_type = self.parse_type()
                previous_base_type = self.strip_declarator_markers(param_type)
            self.skip_newlines()

            param_name = ""
            function_pointer_name = self.parse_function_pointer_parameter_declarator()
            if function_pointer_name is not None:
                param_type += " (*)"
                param_name = function_pointer_name
            elif self.is_declarator_name_token():
                param_name = self.current_token.value
                self.advance()
                self.skip_parameter_attributes()

            if self.match("ELLIPSIS"):
                param_type += " ..."
                self.advance()
                self.skip_newlines()

            if not param_name and self.is_declarator_name_token():
                param_name = self.current_token.value
                self.advance()
                self.skip_parameter_attributes()

            param_type += self.parse_array_suffix()
            self.skip_default_parameter_value()
            params.append({"type": param_type, "name": param_name})

            self.skip_newlines()
            if self.match("COMMA"):
                self.advance()
                self.skip_newlines()
            else:
                break

        return self.value_names.note_parameters(params)

    def parse_expression_statement(self):
        expressions = [self.parse_expression()]
        self.skip_newlines()

        while self.match("COMMA"):
            self.advance()
            self.skip_newlines()
            expressions.append(self.parse_expression())
            self.skip_newlines()

        if self.match("SEMICOLON"):
            self.advance()
            return expressions if len(expressions) > 1 else expressions[0]

        expr = expressions[0]
        if len(expressions) == 1 and self.is_optional_semicolon_macro_statement(expr):
            self.skip_newlines()
            if self.match("SEMICOLON"):
                self.advance()
            return expr

        self.skip_newlines()
        self.consume("SEMICOLON")

        return expressions if len(expressions) > 1 else expressions[0]

    def is_function_qualifier_token_at_pos(self, index):
        if index >= len(self.tokens):
            return False

        token = self.tokens[index]
        return (
            token.type in self.FUNCTION_DECLARATION_SPECIFIER_TOKENS
            or token.type in self.OPENCL_POST_RETURN_FUNCTION_SPECIFIER_TOKENS
            or token.type == "__LAUNCH_BOUNDS__"
            or token.type == "CONSTEXPR"
            or self.is_identifier_function_specifier_token(token)
        )

    def function_name_index_at(self, index):
        linkage_end = self.skip_linkage_specifier_at_pos(index)
        if linkage_end is not None:
            index = linkage_end

        index = self.skip_newlines_at_pos(index)
        index = self.skip_cpp_attributes_at_pos(index)
        index = self.skip_type_attribute_prefixes_at_pos(index)

        index = self.skip_function_specifiers_at_pos(index)
        index = self.skip_type_at_pos(index, allow_unknown_identifier_pointers=True)
        if index is None:
            return None

        index = self.skip_newlines_at_pos(index)
        index = self.skip_post_return_function_specifiers_at_pos(index)

        if self.skip_function_name_at(index) is not None:
            return index

        return None

    def is_function_declaration(self) -> bool:
        index = self.pos

        index = self.skip_cpp_attributes_at_pos(index)
        index = self.skip_type_attribute_prefixes_at_pos(index)
        index = self.skip_function_specifiers_at_pos(index)
        index = self.skip_type_at_pos(
            index, allow_unknown_identifier_pointers=self.block_depth == 0
        )
        if index is not None:
            index = self.skip_newlines_at_pos(index)
            index = self.skip_post_return_function_specifiers_at_pos(index)
            parameter_list_start = self.skip_function_name_at(index)
            if (
                parameter_list_start is not None
                and self.is_plausible_function_parameter_list_at_pos(
                    parameter_list_start
                )
            ):
                return True

        return False

    def skip_function_specifiers_at_pos(self, index):
        while index < len(self.tokens) and (
            self.tokens[index].type in self.FUNCTION_DECLARATION_SPECIFIER_TOKENS
            or self.is_identifier_function_specifier_token(self.tokens[index])
        ):
            index += 1
            index = self.skip_newlines_at_pos(index)
            index = self.skip_cpp_attributes_at_pos(index)
            index = self.skip_type_attribute_prefixes_at_pos(index)
        return index

    def skip_post_return_function_specifiers_at_pos(self, index):
        while index < len(self.tokens):
            index = self.skip_newlines_at_pos(index)
            index = self.skip_cpp_attributes_at_pos(index)
            index = self.skip_type_attribute_prefixes_at_pos(index)
            if index >= len(self.tokens) or not (
                self.tokens[index].type
                in self.OPENCL_POST_RETURN_FUNCTION_SPECIFIER_TOKENS
                or self.is_identifier_function_specifier_token(self.tokens[index])
            ):
                return index
            index += 1
        return index

    def consume_function_name(self):
        name = super().consume_function_name()
        self.skip_newlines()
        return name

    def skip_post_function_qualifiers(self, attributes=None):
        while True:
            previous_pos = self.pos
            super().skip_post_function_qualifiers(attributes)
            self.skip_newlines()
            if self.match("ASM"):
                self.advance()
                self.skip_newlines()
                if self.match("LPAREN"):
                    self.skip_balanced_parentheses()
                continue
            if self.pos == previous_pos:
                return

    def parse_function_with_qualifier(self):
        qualifiers = []
        attributes = []

        while True:
            self.skip_newlines()
            self.skip_cpp_attributes()
            parsed_attributes = self.parse_type_attribute_prefixes()
            if parsed_attributes:
                attributes.extend(parsed_attributes)
                continue
            if self.match("__LAUNCH_BOUNDS__"):
                attributes.append(self.parse_launch_bounds_attribute())
                continue
            if not (
                self.match(*self.FUNCTION_DECLARATION_SPECIFIER_TOKENS)
                or self.is_identifier_function_specifier_token()
            ):
                break
            qualifiers.append(self.current_token.value)
            self.advance()

        return_type = self.parse_type()
        self.skip_newlines()
        self.skip_cpp_attributes()
        attributes.extend(self.parse_type_attribute_prefixes())
        self.skip_newlines()

        while True:
            if self.match("__LAUNCH_BOUNDS__"):
                attributes.append(self.parse_launch_bounds_attribute())
                self.skip_newlines()
                continue
            if not (
                self.match(*self.OPENCL_POST_RETURN_FUNCTION_SPECIFIER_TOKENS)
                or self.is_identifier_function_specifier_token()
            ):
                break
            qualifiers.append(self.current_token.value)
            self.advance()
            self.skip_newlines()
            self.skip_cpp_attributes()
            attributes.extend(self.parse_type_attribute_prefixes())
            self.skip_newlines()

        name = self.consume_function_name()
        self.user_function_names.add(name)

        self.consume("LPAREN")
        params = self.parse_parameter_list()
        self.consume("RPAREN")
        self.skip_newlines()
        return_type = self.parse_trailing_return_type(return_type)
        self.skip_post_function_qualifiers(attributes)
        return_type = self.parse_trailing_return_type(return_type)

        body = None
        if self.match("LBRACE"):
            body = self.parse_block()
        elif self.match("SEMICOLON"):
            self.advance()

        if any(item in self.KERNEL_FUNCTION_SPECIFIER_VALUES for item in qualifiers):
            return KernelNode(return_type, name, params, body, attributes)

        return FunctionNode(return_type, name, params, body, qualifiers, attributes)

    def parse_type(self):
        self.parse_type_attribute_prefixes()
        type_name = super().parse_type()

        if "pipe" in str(type_name).split():
            self.skip_newlines()
            if self.is_current_token_type_start():
                element_type = super().parse_type()
                type_name = f"{type_name} {element_type}".strip()

        return type_name

    def skip_type_at_pos(self, index, allow_unknown_identifier_pointers=False):
        original_index = index
        index = super().skip_type_at_pos(
            index,
            allow_unknown_identifier_pointers=allow_unknown_identifier_pointers,
        )
        if index is None:
            return None

        consumed_values = {
            token.value
            for token in self.tokens[original_index:index]
            if token.type != "NEWLINE"
        }
        index = self.skip_newlines_at_pos(index)
        if (
            "pipe" in consumed_values
            and index < len(self.tokens)
            and self.is_type_start_token_at_pos(index)
        ):
            element_end = super().skip_type_at_pos(
                index,
                allow_unknown_identifier_pointers=allow_unknown_identifier_pointers,
            )
            if element_end is not None:
                return element_end

        return index

    def is_current_token_type_start(self):
        if self.current_token is None:
            return False
        return (
            self.is_builtin_type_token()
            or self.match(*self.VECTOR_TYPE_TOKENS)
            or self.match(*self.RESOURCE_TYPE_TOKENS)
            or self.match(*self.ELABORATED_TYPE_TOKENS)
            or self.match("IDENTIFIER")
        )

    def is_type_start_token_at_pos(self, index):
        return index < len(self.tokens) and (
            self.is_builtin_type_token(self.tokens[index])
            or self.tokens[index].type in self.VECTOR_TYPE_TOKENS
            or self.tokens[index].type in self.RESOURCE_TYPE_TOKENS
            or self.tokens[index].type in self.ELABORATED_TYPE_TOKENS
            or self.tokens[index].type == "IDENTIFIER"
        )

    def skip_function_name_at(self, index):
        if index >= len(self.tokens) or not self.is_function_name_token(
            self.tokens[index]
        ):
            return None

        name = self.tokens[index].value
        index += 1
        index = self.skip_operator_function_suffix_at(index, name)
        if index < len(self.tokens) and self.tokens[index].type == "LT":
            index = self.skip_template_at_pos(index)
            if index is None:
                return None

        while index < len(self.tokens) and self.tokens[index].type == "SCOPE":
            index += 1
            if index < len(self.tokens) and self.tokens[index].type == "TILDE":
                index += 1
            if index >= len(self.tokens) or not self.is_function_name_token(
                self.tokens[index]
            ):
                return None
            name = self.tokens[index].value
            index += 1
            index = self.skip_operator_function_suffix_at(index, name)
            if index < len(self.tokens) and self.tokens[index].type == "LT":
                index = self.skip_template_at_pos(index)
                if index is None:
                    return None

        index = self.skip_newlines_at_pos(index)
        if index < len(self.tokens) and self.tokens[index].type == "LPAREN":
            return index
        return None

    def parse_declaration_qualifiers(self):
        qualifiers = []

        while True:
            if self.match(*self.DECLARATION_QUALIFIER_TOKENS):
                qualifiers.append(self.current_token.value)
                self.advance()
                continue
            next_index = self.skip_newlines_at_pos(self.pos)
            if (
                next_index != self.pos
                and next_index < len(self.tokens)
                and self.tokens[next_index].type in self.DECLARATION_QUALIFIER_TOKENS
            ):
                self.skip_newlines()
                continue
            break

        return qualifiers

    POSTFIX_DECLARATION_QUALIFIER_VALUES = {
        "__constant__",
        "__shared__",
        "__global__",
        "__device__",
        "__generic__",
        "__managed__",
    }

    def extract_postfix_declaration_qualifiers(self, type_name, qualifiers):
        """Move postfix OpenCL address-space qualifiers before the first ``*`` to ``qualifiers``."""
        head, sep, tail = str(type_name).partition("*")
        base_head, bracket, array_tail = head.partition("[")
        kept_tokens = []
        for token in base_head.split():
            if token in self.POSTFIX_DECLARATION_QUALIFIER_VALUES:
                if token not in qualifiers:
                    qualifiers.append(token)
            else:
                kept_tokens.append(token)
        new_head = " ".join(kept_tokens)
        if bracket:
            new_head = f"{new_head}{bracket}{array_tail}"
        if sep:
            return f"{new_head} {sep}{tail}".strip()
        return new_head

    def parse_variable_declaration_type(self, qualifiers, attributes=None):
        attributes = attributes if attributes is not None else []
        saved_pos = self.pos
        saved_token = self.current_token
        type_prefixes = []
        interleaved_qualifiers = []
        saw_integral_sign = False

        self.skip_newlines()
        self.skip_cpp_attributes()
        parsed_attributes = self.parse_type_attribute_prefixes()

        while self.match(
            *self.TYPE_QUALIFIER_TOKENS,
            *self.DECLARATION_QUALIFIER_TOKENS,
        ):
            if self.match(*self.DECLARATION_QUALIFIER_TOKENS):
                interleaved_qualifiers.append(self.current_token.value)
            else:
                if self.current_token.type in {"SIGNED", "UNSIGNED"}:
                    saw_integral_sign = True
                type_prefixes.append(self.current_token.value)
            self.advance()
            self.skip_newlines()
            self.skip_cpp_attributes()
            parsed_attributes.extend(self.parse_type_attribute_prefixes())

        interleaved_qualifiers.extend(self.parse_declaration_qualifiers())
        if type_prefixes or interleaved_qualifiers:
            qualifiers.extend(interleaved_qualifiers)
            self.skip_newlines()
            if self.is_implicit_int_current_type(saw_integral_sign):
                base_type = "int"
            else:
                base_type = self.parse_type()
            qualifiers.extend(self.parse_declaration_qualifiers())
            attributes.extend(parsed_attributes)
            return self.extract_postfix_declaration_qualifiers(
                " ".join([*type_prefixes, base_type]).strip(), qualifiers
            )

        self.pos = saved_pos
        self.current_token = saved_token
        self.skip_newlines()
        self.skip_cpp_attributes()
        attributes.extend(self.parse_type_attribute_prefixes())
        base_type = self.parse_type()
        qualifiers.extend(self.parse_declaration_qualifiers())
        return self.extract_postfix_declaration_qualifiers(base_type, qualifiers)

    def parse_variable_declarator(
        self, base_type, qualifiers, allow_prefix, attributes=None
    ):
        attributes = list(attributes or [])
        if allow_prefix:
            base_type = self.parse_declarator_prefix(base_type)
        self.skip_newlines()
        attributes.extend(self.parse_type_attribute_prefixes())
        block_declarator = self.parse_opencl_block_pointer_declarator()
        if block_declarator is not None:
            name, parameter_suffix = block_declarator
            attributes.extend(self.skip_declarator_attribute_suffixes())
            self.skip_newlines()
            value = self.parse_variable_initializer(base_type)
            return VariableNode(
                self.opencl_block_type_name(base_type, parameter_suffix),
                name,
                value,
                list(qualifiers),
                attributes=attributes,
                is_extern_shared_memory=self.is_extern_shared_memory(qualifiers),
                is_dynamic_shared_memory=False,
            )
        return super().parse_variable_declarator(
            base_type, qualifiers, allow_prefix=False, attributes=attributes
        )

    def is_variable_declaration(self) -> bool:
        # A leading to_private(&x)[0] is a writable call expression. The shared
        # C++ parser would otherwise read (&x) as an array reference declarator.
        if (
            self.match("IDENTIFIER")
            and self.current_token.value in {"to_private", "to_local", "to_global"}
            and self.peek()
            and self.peek().type == "LPAREN"
            and not self.is_identifier_type_name(self.current_token.value)
        ):
            return False
        if super().is_variable_declaration():
            return True

        index = self.pos
        saw_opencl_qualifier = False
        while index < len(self.tokens) and self.tokens[index].type in {
            *self.DECLARATION_QUALIFIER_TOKENS,
            *self.TYPE_QUALIFIER_TOKENS,
        }:
            if self.tokens[index].type in {
                "__CONSTANT__",
                "__DEVICE__",
                "__GENERIC__",
                "__MANAGED__",
                "__SHARED__",
                "READ_ONLY",
                "WRITE_ONLY",
                "READ_WRITE",
            }:
                saw_opencl_qualifier = True
            index += 1
            index = self.skip_newlines_at_pos(index)

        index = self.skip_cpp_attributes_at_pos(index)
        index = self.skip_type_attribute_prefixes_at_pos(index)
        type_end = self.skip_type_at_pos(
            index,
            allow_unknown_identifier_pointers=saw_opencl_qualifier,
        )
        if type_end is None:
            return False

        index = self.skip_newlines_at_pos(type_end)
        block_declarator_end = self.skip_opencl_block_pointer_declarator_at_pos(index)
        if block_declarator_end is not None:
            block_declarator_end = self.skip_newlines_at_pos(block_declarator_end)
            block_declarator_end = self.skip_type_attribute_prefixes_at_pos(
                block_declarator_end
            )
            block_declarator_end = self.skip_newlines_at_pos(block_declarator_end)
            return block_declarator_end < len(self.tokens) and self.tokens[
                block_declarator_end
            ].type in {
                "SEMICOLON",
                "ASSIGN",
                "COMMA",
            }

        index = self.skip_newlines_at_pos(type_end)
        while index < len(self.tokens) and self.tokens[index].type in {
            "ASTERISK",
            "STAR",
            *self.TYPE_REFERENCE_TOKENS,
            *self.POSTFIX_TYPE_QUALIFIER_TOKENS,
        }:
            index += 1
            index = self.skip_postfix_type_qualifiers_at_pos(index)
            index = self.skip_newlines_at_pos(index)

        declarator_name_end = self.skip_variable_declarator_name_at_pos(index)
        if declarator_name_end is None:
            return False

        index = self.skip_newlines_at_pos(declarator_name_end)
        index = self.skip_array_suffix_at_pos(index)
        index = self.skip_newlines_at_pos(index)
        index = self.skip_type_attribute_prefixes_at_pos(index)
        index = self.skip_newlines_at_pos(index)
        return index < len(self.tokens) and self.tokens[index].type in {
            "SEMICOLON",
            "ASSIGN",
            "LBRACKET",
            "LPAREN",
            "LBRACE",
            "COMMA",
        }

    def skip_opencl_qualifiers_at_pos(self, index):
        while index < len(self.tokens) and self.tokens[index].type in {
            *self.DECLARATION_QUALIFIER_TOKENS,
            *self.TYPE_QUALIFIER_TOKENS,
        }:
            index += 1
            index = self.skip_newlines_at_pos(index)
        return index

    def parse_type_alias_declarator(self, base_type, allow_prefix):
        alias_type = base_type
        if allow_prefix:
            alias_type = self.parse_declarator_prefix(alias_type)
        self.parse_type_attribute_prefixes()

        block_declarator = self.parse_opencl_block_pointer_declarator()
        if block_declarator is not None:
            name, parameter_suffix = block_declarator
            self.type_aliases.add(name)
            return TypeAliasNode(
                self.opencl_block_type_name(alias_type, parameter_suffix), name
            )

        function_pointer_name = self.parse_function_pointer_parameter_declarator()
        if function_pointer_name is not None:
            alias_type += " (*)"
            self.type_aliases.add(function_pointer_name)
            return TypeAliasNode(alias_type, function_pointer_name)

        name = self.consume_declarator_name_token().value
        self.skip_newlines()
        self.skip_declarator_attribute_suffixes()
        if self.match("LPAREN"):
            self.consume_function_type_parameter_list()
            self.skip_declarator_attribute_suffixes()
            self.type_aliases.add(name)
            return TypeAliasNode(alias_type, name)

        alias_type += self.parse_array_suffix()
        self.skip_declarator_attribute_suffixes()
        self.type_aliases.add(name)
        self.opencl_type_alias_targets[name] = alias_type
        return TypeAliasNode(alias_type, name)

    def parse_typedef_alias(self):
        if not self.match("TYPEDEF"):
            return super().parse_typedef_alias()

        typedef_pos = self.pos
        index = self.skip_newlines_at_pos(self.pos + 1)
        if index < len(self.tokens) and self.tokens[index].type == "UNION":
            self.consume("TYPEDEF")
            return self.parse_typedef_union_alias()

        self.pos = typedef_pos
        self.current_token = self.tokens[self.pos]
        return super().parse_typedef_alias()

    def parse_typedef_union_alias(self):
        self.consume("UNION")
        self.skip_newlines()

        tag_name = None
        if self.match("IDENTIFIER"):
            tag_name = self.current_token.value
            self.advance()

        self.skip_newlines()
        if not self.match("LBRACE"):
            alias = self.parse_type_alias_declarator(
                f"union {tag_name}", allow_prefix=True
            )
            if self.match("SEMICOLON"):
                self.advance()
            return alias

        self.consume("LBRACE")
        members = self.parse_struct_members(tag_name)
        self.consume("RBRACE")

        alias_base_type = f"union {tag_name}" if tag_name else "union <anonymous>"
        aliases = []
        self.skip_newlines()
        while self.current_token and not self.match("SEMICOLON"):
            aliases.append(
                self.parse_type_alias_declarator(alias_base_type, allow_prefix=True)
            )
            self.skip_newlines()
            if not self.match("COMMA"):
                break
            self.advance()
            self.skip_newlines()

        alias_name = aliases[0].name if aliases else tag_name
        if not alias_name:
            self.error("Expected typedef union alias name")

        if self.match("SEMICOLON"):
            self.advance()
        self.type_aliases.add(alias_name)

        extra_aliases = []
        for alias in aliases[1:]:
            alias.alias_type = self.replace_typedef_record_base_type(
                alias.alias_type, alias_base_type, alias_name
            )
            extra_aliases.append(alias)

        union_node = StructNode(alias_name, members)
        union_node.is_union = True
        return [union_node, *extra_aliases] if extra_aliases else union_node

    def consume_declarator_name_token(self):
        if self.is_declarator_name_token():
            token = self.current_token
            self.advance()
            return token
        return self.consume("IDENTIFIER")

    def is_function_pointer_parameter_start_at_pos(self, index):
        if super().is_function_pointer_parameter_start_at_pos(index):
            return True

        type_end = self.skip_type_at_pos(index, allow_unknown_identifier_pointers=True)
        return (
            type_end is not None
            and self.skip_opencl_block_pointer_declarator_at_pos(type_end) is not None
        )

    def is_plausible_function_parameter_at_pos(self, index):
        if super().is_plausible_function_parameter_at_pos(index):
            return True

        type_end = self.skip_type_at_pos(index, allow_unknown_identifier_pointers=True)
        if type_end is None:
            return False

        index = self.skip_opencl_block_pointer_declarator_at_pos(type_end)
        if index is None:
            return False

        index = self.skip_newlines_at_pos(index)
        index = self.skip_cpp_attributes_at_pos(index)
        return index < len(self.tokens) and self.tokens[index].type in {
            "COMMA",
            "RPAREN",
            "ASSIGN",
        }

    def parse_opencl_block_pointer_declarator(self):
        if not self.is_opencl_block_pointer_declarator():
            return None

        self.consume("LPAREN")
        self.skip_newlines()
        self.consume("XOR")
        self.skip_newlines()

        while self.match(*self.POSTFIX_TYPE_QUALIFIER_TOKENS):
            self.advance()
            self.skip_newlines()

        name = ""
        if self.is_declarator_name_token():
            name = self.current_token.value
            self.advance()
            self.skip_newlines()

        while self.match(*self.POSTFIX_TYPE_QUALIFIER_TOKENS):
            self.advance()
            self.skip_newlines()

        self.consume("RPAREN")
        self.skip_newlines()

        parameter_suffix = ""
        if self.match("LPAREN"):
            parameter_suffix = self.format_opencl_block_parameter_suffix(
                self.consume_balanced_token_values("LPAREN", "RPAREN")
            )

        return name, parameter_suffix

    def is_opencl_block_pointer_declarator(self):
        if not self.match("LPAREN"):
            return False
        index = self.skip_newlines_at_pos(self.pos + 1)
        return index < len(self.tokens) and self.tokens[index].type == "XOR"

    def skip_opencl_block_pointer_declarator_at_pos(self, index):
        index = self.skip_newlines_at_pos(index)
        if index >= len(self.tokens) or self.tokens[index].type != "LPAREN":
            return None

        index = self.skip_newlines_at_pos(index + 1)
        if index >= len(self.tokens) or self.tokens[index].type != "XOR":
            return None

        index = self.skip_newlines_at_pos(index + 1)
        while (
            index < len(self.tokens)
            and self.tokens[index].type in self.POSTFIX_TYPE_QUALIFIER_TOKENS
        ):
            index = self.skip_newlines_at_pos(index + 1)

        if self.is_declarator_name_token_at(index):
            index = self.skip_newlines_at_pos(index + 1)

        while (
            index < len(self.tokens)
            and self.tokens[index].type in self.POSTFIX_TYPE_QUALIFIER_TOKENS
        ):
            index = self.skip_newlines_at_pos(index + 1)

        if index >= len(self.tokens) or self.tokens[index].type != "RPAREN":
            return None

        index = self.skip_newlines_at_pos(index + 1)
        if index < len(self.tokens) and self.tokens[index].type == "LPAREN":
            index = self.skip_balanced_tokens_at_pos(index, "LPAREN", "RPAREN")

        return index

    def format_opencl_block_parameter_suffix(self, values):
        text = " ".join(value for value in values if value != "\n")
        return re.sub(r"\s+", " ", text).strip()

    def opencl_block_type_name(self, base_type, parameter_suffix=""):
        suffix = f" {parameter_suffix}" if parameter_suffix else ""
        return f"__opencl_block {base_type}{suffix}".strip()

    def parse_function_pointer_parameter_declarator(self):
        block_declarator = self.parse_opencl_block_pointer_declarator()
        if block_declarator is not None:
            name, _parameter_suffix = block_declarator
            return name

        if not (
            self.match("LPAREN")
            and self.peek()
            and self.peek().type in {"ASTERISK", "STAR"}
        ):
            return None

        self.consume("LPAREN")
        self.advance()

        while self.match(*self.POSTFIX_TYPE_QUALIFIER_TOKENS):
            self.advance()

        name = ""
        if self.is_declarator_name_token():
            name = self.current_token.value
            self.advance()

        self.consume("RPAREN")

        if self.match("LPAREN"):
            self.skip_balanced_parentheses()

        return name

    def parse_simple_function(self):
        qualifiers = []
        attributes = []
        self.skip_cpp_attributes()
        attributes.extend(self.parse_type_attribute_prefixes())
        while (
            self.match(*self.FUNCTION_DECLARATION_SPECIFIER_TOKENS)
            or self.is_identifier_function_specifier_token()
        ):
            qualifiers.append(self.current_token.value)
            self.advance()
            self.skip_cpp_attributes()
            attributes.extend(self.parse_type_attribute_prefixes())

        return_type = self.parse_type()
        self.skip_newlines()
        self.skip_cpp_attributes()
        attributes.extend(self.parse_type_attribute_prefixes())
        self.skip_newlines()
        while (
            self.match(*self.OPENCL_POST_RETURN_FUNCTION_SPECIFIER_TOKENS)
            or self.is_identifier_function_specifier_token()
        ):
            qualifiers.append(self.current_token.value)
            self.advance()
            self.skip_newlines()
            self.skip_cpp_attributes()
            attributes.extend(self.parse_type_attribute_prefixes())
            self.skip_newlines()

        name = self.consume_function_name()
        self.user_function_names.add(name)
        self.consume("LPAREN")
        params = self.parse_parameter_list()
        self.consume("RPAREN")
        self.skip_newlines()
        return_type = self.parse_trailing_return_type(return_type)
        self.skip_post_function_qualifiers(attributes)
        return_type = self.parse_trailing_return_type(return_type)

        body = None
        if self.match("LBRACE"):
            body = self.parse_block()
        elif self.match("SEMICOLON"):
            self.advance()

        if any(item in self.KERNEL_FUNCTION_SPECIFIER_VALUES for item in qualifiers):
            return KernelNode(return_type, name, params, body, attributes)

        return FunctionNode(return_type, name, params, body, qualifiers, attributes)

    def parse_primary_expression(self):
        if self.is_opencl_statement_expression_start():
            return self.parse_opencl_statement_expression()
        if self.is_opencl_vector_constructor_cast():
            return self.parse_opencl_vector_constructor_cast()
        if self.match("XOR"):
            return self.parse_opencl_block_literal()
        return super().parse_primary_expression()

    def parse_opencl_block_literal(self):
        self.consume("XOR")
        self.skip_newlines()

        params = []
        if self.match("LPAREN"):
            self.consume("LPAREN")
            params = self.parse_parameter_list()
            self.consume("RPAREN")
            self.skip_newlines()

        if not self.match("LBRACE"):
            self.error("Expected block literal body")

        if not params:
            start = self.pos
            statements = self.parse_block()
            body = self.format_opencl_block_body(
                [token.value for token in self.tokens[start : self.pos]]
            )
            return OpenCLBlockLiteralNode(params, body, statements)
        body = self.format_opencl_block_body(
            self.consume_balanced_token_values("LBRACE", "RBRACE")
        )
        return OpenCLBlockLiteralNode(params, body)

    def format_opencl_block_body(self, values):
        text = " ".join(value for value in values if value != "\n")
        return re.sub(r"\s+", " ", text).strip()

    def is_opencl_statement_expression_start(self):
        if not self.match("LPAREN"):
            return False

        block_start = self.skip_newlines_at_pos(self.pos + 1)
        return (
            block_start < len(self.tokens) and self.tokens[block_start].type == "LBRACE"
        )

    def parse_opencl_statement_expression(self):
        self.consume("LPAREN")
        self.skip_newlines()
        statements = self.parse_block()
        self.skip_newlines()
        self.consume("RPAREN")
        return OpenCLStatementExpressionNode(statements)

    def parse_unary_expression(self):
        self.skip_newlines()
        return super().parse_unary_expression()

    def parse_statement(self):
        if self.is_opencl_macro_block_statement():
            return self.parse_opencl_macro_block_statement()
        if self.match(*self.ELABORATED_TYPE_TOKENS):
            if self.is_function_declaration():
                return self.parse_simple_function()
            if self.is_variable_declaration():
                declarations = self.parse_variable_declaration_list()
                return declarations if len(declarations) > 1 else declarations[0]
        return super().parse_statement()

    def is_opencl_macro_block_statement(self):
        if not (
            self.match("IDENTIFIER")
            and self.current_token.value.isupper()
            and any(char.isalpha() for char in self.current_token.value)
        ):
            return False

        index = self.skip_newlines_at_pos(self.pos + 1)
        if index >= len(self.tokens) or self.tokens[index].type != "LPAREN":
            return False

        depth = 0
        saw_block_argument = False
        while index < len(self.tokens):
            token_type = self.tokens[index].type
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    return saw_block_argument
            elif token_type == "LBRACE" and depth in {1, 2}:
                saw_block_argument = True
                index = self.skip_balanced_group_at_pos(index, "LBRACE", "RBRACE")
                if index is None:
                    return False
                continue
            index += 1

        return False

    def parse_opencl_macro_block_statement(self):
        name = self.consume("IDENTIFIER").value
        self.skip_newlines()
        args = self.consume_raw_opencl_macro_arguments()
        if self.match("SEMICOLON"):
            self.advance()
        return OpenCLMacroBlockNode(name, args)

    def consume_raw_opencl_macro_arguments(self):
        self.consume("LPAREN")
        args = [[]]
        depth = 1
        brace_depth = 0

        while self.current_token and depth > 0:
            token = self.current_token

            if token.type == "LPAREN":
                depth += 1
                args[-1].append(token)
                self.advance()
                continue

            if token.type == "RPAREN":
                depth -= 1
                if depth == 0:
                    self.advance()
                    break
                args[-1].append(token)
                self.advance()
                continue

            if token.type == "LBRACE":
                brace_depth += 1
            elif token.type == "RBRACE":
                brace_depth = max(0, brace_depth - 1)

            if token.type == "COMMA" and depth == 1 and brace_depth == 0:
                args.append([])
                self.advance()
                continue

            args[-1].append(token)
            self.advance()

        if depth != 0:
            self.error("Unterminated OpenCL macro argument list")

        return [
            " ".join(token.value for token in arg if token.type != "NEWLINE").strip()
            for arg in args
        ]

    @with_own_scope
    def parse_for_statement(self):
        self.consume("FOR")
        self.skip_newlines()
        self.consume("LPAREN")
        self.skip_newlines()

        if self.is_range_for_statement():
            return self.parse_range_for_statement()

        init = None
        if not self.match("SEMICOLON"):
            if self.is_variable_declaration():
                init_declarations = self.parse_variable_declaration_list(
                    consume_semicolon=False
                )
                init = (
                    init_declarations
                    if len(init_declarations) > 1
                    else init_declarations[0]
                )
            else:
                init = self.parse_for_update_expression()
        self.skip_newlines()
        self.consume("SEMICOLON")
        self.skip_newlines()

        condition = None
        if not self.match("SEMICOLON"):
            condition = self.parse_expression()
        self.skip_newlines()
        self.consume("SEMICOLON")
        self.skip_newlines()

        update = None
        if not self.match("RPAREN"):
            update = self.parse_for_update_expression()
        self.skip_newlines()
        self.consume("RPAREN")

        self.skip_newlines()
        body = self.parse_statement()

        return ForNode(init, condition, update, body)

    def is_opencl_vector_constructor_cast(self):
        if not self.match("LPAREN"):
            return False

        type_start = self.skip_newlines_at_pos(self.pos + 1)
        type_end = self.skip_type_at_pos(
            type_start,
            allow_unknown_identifier_pointers=True,
        )
        if (
            type_end is None
            or type_end + 1 >= len(self.tokens)
            or self.tokens[type_end].type != "RPAREN"
            or self.tokens[type_end + 1].type != "LPAREN"
        ):
            return False

        parts = [
            token.value
            for token in self.tokens[type_start:type_end]
            if token.type != "NEWLINE"
            and token.type not in {
                *self.TYPE_QUALIFIER_TOKENS,
                *self.POSTFIX_TYPE_QUALIFIER_TOKENS,
            }
        ]
        if len(parts) != 1:
            return False
        if self.is_opencl_vector_type_name(parts[0]):
            return True
        if self.is_opencl_vector_type_name(
            self.resolve_opencl_alias_to_vector_type(parts[0])
        ):
            return True
        return self.is_probable_identifier_type_name(
            parts[0]
        ) and self.has_top_level_comma_in_group_at_pos(type_end + 1)

    def parse_opencl_vector_constructor_cast(self):
        self.consume("LPAREN")
        target_type = self.parse_type()
        target_type = self.unqualified_opencl_vector_constructor_type(target_type)
        self.consume("RPAREN")
        self.consume("LPAREN")
        args = self.parse_argument_list()
        self.consume("RPAREN")
        return FunctionCallNode(target_type, args)

    def unqualified_opencl_vector_constructor_type(self, type_name):
        parts = [
            part
            for part in str(type_name).split()
            if part not in self.OPENCL_VECTOR_CONSTRUCTOR_QUALIFIERS
        ]
        if len(parts) == 1 and self.is_opencl_vector_type_name(parts[0]):
            return parts[0]
        if len(parts) == 1:
            resolved = self.resolve_opencl_alias_to_vector_type(parts[0])
            if self.is_opencl_vector_type_name(resolved):
                return resolved
        return type_name

    def resolve_opencl_alias_to_vector_type(self, type_name):
        seen = set()
        current = str(type_name).strip()
        while current in self.opencl_type_alias_targets and current not in seen:
            seen.add(current)
            current = self.opencl_type_alias_targets[current].strip()
        return current

    def has_top_level_comma_in_group_at_pos(self, index):
        if index >= len(self.tokens) or self.tokens[index].type != "LPAREN":
            return False

        depth = 0
        while index < len(self.tokens):
            token_type = self.tokens[index].type
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    return False
            elif token_type == "COMMA" and depth == 1:
                return True
            index += 1

        return False

    def is_opencl_vector_type_name(self, type_name):
        return bool(
            re.fullmatch(
                r"(?:char|uchar|short|ushort|int|uint|long|ulong|float|double|half)"
                r"(?:2|3|4|8|16)",
                str(type_name),
            )
        )

    def is_cast_type_sequence(self, start, end):
        if super().is_cast_type_sequence(start, end):
            return True

        tokens = [token for token in self.tokens[start:end] if token.type != "NEWLINE"]
        index = 0
        saw_integral_sign = False
        while index < len(tokens) and tokens[index].type in self.TYPE_QUALIFIER_TOKENS:
            if tokens[index].type in {"SIGNED", "UNSIGNED"}:
                saw_integral_sign = True
            index += 1

        if not saw_integral_sign:
            return False

        return index < len(tokens) and all(
            token.type in {"ASTERISK", "STAR", *self.POSTFIX_TYPE_QUALIFIER_TOKENS}
            for token in tokens[index:]
        )

    def is_cast_expression(self):
        if not self.match("LPAREN"):
            return False

        type_start = self.skip_newlines_at_pos(self.pos + 1)
        type_end = self.skip_type_at_pos(
            type_start,
            allow_unknown_identifier_pointers=True,
        )
        if type_end is not None and type_end < len(self.tokens):
            after_type = self.skip_newlines_at_pos(type_end + 1)
            if (
                self.tokens[type_end].type == "RPAREN"
                and after_type < len(self.tokens)
                and self.tokens[after_type].type in self.NON_CAST_FOLLOW_TOKENS
            ):
                return False

        return super().is_cast_expression()

    def is_identifier_type_name(self, type_name):
        return (
            type_name in self.OPENCL_IDENTIFIER_TYPE_NAMES
            or self.is_opencl_vector_type_name(type_name)
            or super().is_identifier_type_name(type_name)
        )

    def is_probable_identifier_type_name(self, type_name):
        if super().is_probable_identifier_type_name(type_name):
            return True
        if not isinstance(type_name, str) or not type_name:
            return False
        return (
            type_name in {"T", "U"}
            or type_name.endswith("Type")
            or type_name.endswith("_type")
            or type_name.startswith(("real", "Real"))
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*T\d*", type_name)
            or type_name in {"Ti", "To", "Tk", "Tv", "accType"}
        )


def parse_opencl_code(code: str) -> OpenCLProgramNode:
    """Parse OpenCL source text and return the backend AST."""
    lexer = OpenCLLexer(code)
    tokens = lexer.tokenize()
    parser = OpenCLParser(tokens)
    return parser.parse()
