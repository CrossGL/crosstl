"""Parser for Slang source AST construction."""

import re

from crosstl.translator.loop_controls import hinted_loop, source_loop_attribute
from crosstl.translator.refusals import SlangSyntaxError

from ...translator.declared_values import names_a_value
from ..import_refusals import SlangImportRefused
from .slang_classes import NewNode
from .slang_descriptor_handles import handle_type
from .slang_spirv_assembly import has_counterparts, parse_spirv_assembly
from .slang_stage_switch import StageSwitchNode
from .slang_strings import print_arguments, string_literal
from .slang_target_switch import TargetSwitchNode
from .slang_unnamed_enums import enumerator_constants, enumerator_members
from .SlangAst import *
from .SlangLexer import *

_SIZED_SCALAR = re.compile(r"(?:u?int|float)(?:8|16|32|64)_t")
# The operators that stand in front of an operand and behind one.
_SIGNS = {"PLUS", "MINUS", "INCREMENT", "DECREMENT"}


class SlangParser:
    """Parse Slang tokens into the Slang backend AST."""

    DECLARATION_TYPE_TOKENS = {"FLOAT", "FVECTOR", "INT", "UINT", "BOOL", "MATRIX"}
    RESOURCE_TYPE_TOKENS = {"TEXTURE2D", "SAMPLER_STATE"}
    QUALIFIER_TOKENS = {"CONST", "CONSTEXPR", "INLINE", "STATIC"}
    IDENTIFIER_QUALIFIERS = {
        "uniform",
        "in",
        "out",
        "inout",
        "public",
        "internal",
        "private",
        "__global",
        "__extern_cpp",
        "extern",
        "precise",
        "groupshared",
        "globallycoherent",
        "flat",
        "linear",
        "centroid",
        "sample",
        "highp",
        "mediump",
        "lowp",
        "no_diff",
        "dynamic_uniform",
        "nointerpolation",
        "noperspective",
        "override",
        "pervertex",
        "row_major",
        "column_major",
        "snorm",
        "unorm",
        "dyn",
        "MATRIX_LAYOUT",
        "__prefix",
        "__postfix",
        "__exported",
        "__ref",
        "__constref",
        "__func_extension",
        "expand",
        "each",
    }
    DECLARATION_ANNOTATION_PREFIXES = {
        "KnownBuiltin",
        "TreatAsDifferentiable",
        "__FunctionInterface",
        "__builtin_requirement",
        "__glsl_extension",
        "__implicit_conversion",
        "__intrinsic_op",
        "__magic_type",
        "__readNone",
        "__target_intrinsic",
        "__unsafeForceInlineEarly",
    }
    OPERATOR_SYMBOL_TOKENS = {
        "PLUS",
        "MINUS",
        "MULTIPLY",
        "DIVIDE",
        "MOD",
        "EQUAL",
        "NOT_EQUAL",
        "LESS_THAN",
        "LESS_EQUAL",
        "GREATER_THAN",
        "GREATER_EQUAL",
        "AND",
        "OR",
        "NOT",
        "BITWISE_NOT",
        "EQUALS",
        "PLUS_EQUALS",
        "MINUS_EQUALS",
        "MULTIPLY_EQUALS",
        "DIVIDE_EQUALS",
        "ASSIGN_MOD",
        "ASSIGN_AND",
        "ASSIGN_OR",
        "ASSIGN_XOR",
        "BITWISE_SHIFT_LEFT",
        "ASSIGN_SHIFT_LEFT",
        "BITWISE_SHIFT_RIGHT",
        "ASSIGN_SHIFT_RIGHT",
        "INCREMENT",
        "DECREMENT",
        "BITWISE_AND",
        "BITWISE_OR",
        "BITWISE_XOR",
        "COMMA",
    }
    GEOMETRY_INPUT_PRIMITIVE_QUALIFIERS = {
        "point",
        "line",
        "triangle",
        "lineadj",
        "triangleadj",
    }
    MESH_OUTPUT_PARAMETER_QUALIFIERS = {"indices", "vertices", "primitives"}
    # ``in payload P payload``: a mesh entry point's task payload (Slang follows HLSL's mesh shader syntax).
    MESH_PAYLOAD_PARAMETER_QUALIFIERS = {"payload"}
    STANDALONE_LAYOUT_DECLARATION_QUALIFIERS = {"buffer"}
    MODERN_VARIABLE_KEYWORDS = {"let", "var"}
    BUILTIN_IDENTIFIER_TYPES = {
        "double",
        "double2",
        "double3",
        "double4",
        "half",
        "half2",
        "half3",
        "half4",
        "int2",
        "int3",
        "int4",
        "uint2",
        "uint3",
        "uint4",
        "bool2",
        "bool3",
        "bool4",
    }
    TYPE_NAME_TOKENS = (
        DECLARATION_TYPE_TOKENS | RESOURCE_TYPE_TOKENS | {"IDENTIFIER", "VOID"}
    )
    TOP_LEVEL_DECLARATION_TOKENS = (
        TYPE_NAME_TOKENS | QUALIFIER_TOKENS | {"GENERIC", "TYPEALIAS"}
    )
    ASSIGNMENT_TOKENS = (
        "EQUALS",
        "PLUS_EQUALS",
        "MINUS_EQUALS",
        "MULTIPLY_EQUALS",
        "DIVIDE_EQUALS",
        "ASSIGN_MOD",
        "ASSIGN_AND",
        "ASSIGN_OR",
        "ASSIGN_XOR",
        "ASSIGN_SHIFT_LEFT",
        "ASSIGN_SHIFT_RIGHT",
    )
    DECLARATION_FOLLOW_TOKENS = set(ASSIGNMENT_TOKENS) | {
        "SEMICOLON",
        "COMMA",
        "COLON",
        "LBRACKET",
    }
    EXPRESSION_TYPE_OPERAND_TOKENS = (
        DECLARATION_TYPE_TOKENS | RESOURCE_TYPE_TOKENS | {"GENERIC", "VOID"}
    )
    EXPRESSION_PACK_MARKER_IDENTIFIERS = {"expand", "each"}
    CONTEXTUAL_IDENTIFIER_TOKENS = {"IDENTIFIER", "MODULE"}

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self.current_token = self.tokens[self.pos]
        self.anonymous_struct_counter = 0
        self._declared_struct_names = None
        self.skip_comments()

    def skip_comments(self):
        while self.current_token[0] in ["COMMENT_SINGLE", "COMMENT_MULTI"]:
            self.eat(self.current_token[0])

    def expect_end_of_input(self):
        if self.current_token[0] != "EOF":
            raise SlangSyntaxError(f"Expected EOF, got {self.current_token[0]}")

    def eat(self, token_type):
        # The end of input is never consumed: a construct that reads past it is unterminated.
        if token_type == "EOF" and self.current_token[0] == "EOF":
            raise SlangSyntaxError("Unexpected end of input")
        if self.current_token[0] == token_type:
            self.pos += 1
            self.current_token = (
                self.tokens[self.pos] if self.pos < len(self.tokens) else ("EOF", None)
            )
            self.skip_comments()
        else:
            raise SlangSyntaxError(
                f"Expected {token_type}, got {self.current_token[0]}"
            )

    def parse_contextual_identifier(self):
        if self.current_token[0] not in self.CONTEXTUAL_IDENTIFIER_TOKENS:
            raise SlangSyntaxError(f"Expected IDENTIFIER, got {self.current_token[0]}")
        value = self.current_token[1]
        self.eat(self.current_token[0])
        return value

    def parse(self):
        shader = self.parse_shader()
        self.expect_end_of_input()
        return shader

    def parse_shader(self):
        imports = []
        exports = []
        includes = []
        modules = []
        implementing_modules = []
        functions = []
        structs = []
        interfaces = []
        extensions = []
        typedefs = []
        enums = []
        cbuffers = []
        global_variables = []
        while self.current_token[0] != "EOF":
            pending_attributes = []
            while self.current_token[0] == "LBRACKET":
                pending_attributes.extend(self.parse_attribute_list())
            if self.current_token[0] == "EOF":
                break

            declaration_token = self.peek_declaration_token_type()

            if declaration_token == "IMPORT":
                imports.append(self.parse_qualified_import())
            elif declaration_token == "INCLUDE":
                includes.append(self.parse_qualified_include())
            elif declaration_token == "MODULE":
                modules.append(self.parse_qualified_module_declaration())
            elif declaration_token == "IMPLEMENTING":
                implementing_modules.append(
                    self.parse_qualified_implementing_declaration()
                )
            elif self.is_glsl_precision_declaration_start():
                self.parse_glsl_precision_declaration()
            elif self.current_token[0] == "EXPORT":
                exported = self.parse_export(attributes=pending_attributes)
                if isinstance(exported.item, TypedefNode):
                    typedefs.append(exported.item)
                else:
                    exports.append(exported)
            elif declaration_token == "INTERFACE":
                interfaces.append(self.parse_interface())
            elif (
                declaration_token == "STRUCT"
                or self.is_class_declaration_start()
                or self.is_generic_prefixed_struct_declaration_start()
            ):
                struct = self.parse_struct()
                if isinstance(struct, TypedefNode):
                    typedefs.append(struct)
                    continue
                structs.append(struct)
                global_variables.extend(
                    getattr(struct, "variable_declarations", []) or []
                )
            elif (
                declaration_token == "EXTENSION"
                or self.is_generic_prefixed_extension_declaration_start()
            ):
                extensions.append(self.parse_extension())
            elif declaration_token in {"CBUFFER", "TBUFFER"}:
                block = self.parse_cbuffer(attributes=pending_attributes)
                block.preceding_variables = len(global_variables)
                cbuffers.append(block)
            elif self.is_glsl_interface_block_declaration_start():
                cbuffers.append(
                    self.parse_glsl_interface_block(attributes=pending_attributes)
                )
            elif self.is_standalone_layout_declaration_start():
                self.skip_semicolon_terminated_declaration()
            elif declaration_token == "ENUM":
                enum = self.parse_enum(pending_attributes)
                if enum.name is None:
                    global_variables.extend(enumerator_constants(enum))
                else:
                    enums.append(enum)
            elif (
                declaration_token in {
                    "TYPEDEF",
                    "TYPEALIAS",
                }
                or self.is_generic_prefixed_typedef_declaration_start()
            ):
                typedefs.append(self.parse_typedef())
            elif self.is_namespace_declaration_start():
                global_variables.extend(self.parse_namespace_declaration())
            elif self.is_global_generic_value_param_declaration_start():
                global_variables.append(
                    self.parse_global_generic_value_param(attributes=pending_attributes)
                )
            elif self.is_require_capability_declaration_start():
                self.skip_semicolon_terminated_declaration()
            elif self.is_using_declaration_start():
                self.skip_semicolon_terminated_declaration()
            elif self.is_namespace_marker_macro_start():
                self.eat("IDENTIFIER")
            elif self.is_top_level_macro_invocation_start():
                self.skip_top_level_macro_invocation()
            elif self.current_token[0] in self.TOP_LEVEL_DECLARATION_TOKENS:
                if self.is_func_keyword_declaration_start():
                    functions.append(
                        self.parse_func_keyword_function(
                            attributes=pending_attributes,
                            allow_signature=True,
                        )
                    )
                elif self.is_function():
                    functions.append(
                        self.parse_function(
                            attributes=pending_attributes,
                            allow_signature=True,
                        )
                    )
                else:
                    self.append_parsed_statement(
                        global_variables,
                        self.parse_global_variable(attributes=pending_attributes),
                    )
            else:
                self.eat(self.current_token[0])

        return ShaderNode(
            functions=functions,
            structs=structs,
            global_variables=global_variables,
            imports=imports,
            exports=exports,
            typedefs=typedefs,
            cbuffers=cbuffers,
            interfaces=interfaces,
            extensions=extensions,
            enums=enums,
            includes=includes,
            modules=modules,
            implementing_modules=implementing_modules,
        )

    def is_function(self):
        if self.is_func_keyword_declaration_start():
            return True

        if self.is_function_extension_declaration_start():
            return True

        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        current_pos = self.skip_leading_global_scope_tokens(current_pos)
        if current_pos >= len(self.tokens) or self.tokens[current_pos][0] == "EOF":
            return False

        current_pos += 1
        current_pos = self.skip_generic_type_suffix_tokens(current_pos)
        current_pos = self.skip_qualified_type_suffix_tokens(current_pos)
        current_pos = self.skip_type_array_suffix_tokens(current_pos)
        current_pos = self.skip_pointer_declarator_tokens(current_pos)
        if self.is_operator_identifier_at(current_pos):
            current_pos = self.skip_operator_function_name_tokens(current_pos)
        else:
            if self.tokens[current_pos][0] != "IDENTIFIER":
                return False
            current_pos += 1
        current_pos = self.skip_generic_type_suffix_tokens(current_pos)
        return self.tokens[current_pos][0] == "LPAREN"

    def is_function_extension_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        if current_pos + 1 >= len(self.tokens):
            return False
        return (
            self.tokens[current_pos][0] == "IDENTIFIER"
            and self.tokens[current_pos][1] in {"__apply", "fwd_diff", "bwd_diff"}
            and self.tokens[current_pos + 1][0] == "LPAREN"
        )

    def is_func_keyword_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        return (
            current_pos + 2 < len(self.tokens)
            and self.tokens[current_pos] == ("IDENTIFIER", "func")
            and self.tokens[current_pos + 1][0] == "IDENTIFIER"
            and self.tokens[current_pos + 2][0] in {"LESS_THAN", "LPAREN"}
        )

    def is_operator_identifier_at(self, index):
        return (
            index < len(self.tokens)
            and self.tokens[index][0] == "IDENTIFIER"
            and self.tokens[index][1] == "operator"
        )

    def skip_operator_function_name_tokens(self, current_pos):
        if not self.is_operator_identifier_at(current_pos):
            return current_pos

        current_pos += 1
        if current_pos >= len(self.tokens):
            return current_pos

        token_type = self.tokens[current_pos][0]
        if (
            token_type == "LPAREN"
            and current_pos + 2 < len(self.tokens)
            and self.tokens[current_pos + 1][0] == "RPAREN"
            and self.tokens[current_pos + 2][0] == "LPAREN"
        ):
            return current_pos + 2
        if (
            token_type == "LBRACKET"
            and current_pos + 2 < len(self.tokens)
            and self.tokens[current_pos + 1][0] == "RBRACKET"
            and self.tokens[current_pos + 2][0] == "LPAREN"
        ):
            return current_pos + 2
        if token_type in self.OPERATOR_SYMBOL_TOKENS:
            return current_pos + 1
        return current_pos

    def is_namespace_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(self.pos)
        body_pos = self.namespace_declaration_body_index(current_pos)
        return body_pos is not None and self.tokens[body_pos][0] == "LBRACE"

    def namespace_declaration_body_index(self, index):
        if index >= len(self.tokens) or self.tokens[index] != (
            "IDENTIFIER",
            "namespace",
        ):
            return None

        current_pos = index + 1
        if (
            current_pos >= len(self.tokens)
            or self.tokens[current_pos][0] != "IDENTIFIER"
        ):
            return None

        current_pos += 1
        while current_pos < len(self.tokens):
            if self.tokens[current_pos][0] == "DOT":
                delimiter_width = 1
            elif (
                self.tokens[current_pos][0] == "COLON"
                and current_pos + 1 < len(self.tokens)
                and self.tokens[current_pos + 1][0] == "COLON"
            ):
                delimiter_width = 2
            else:
                break

            segment_pos = current_pos + delimiter_width
            if (
                segment_pos >= len(self.tokens)
                or self.tokens[segment_pos][0] != "IDENTIFIER"
            ):
                break
            current_pos = segment_pos + 1

        return current_pos

    def parse_namespace_declaration(self):
        self.parse_qualifiers()
        self.eat("IDENTIFIER")
        namespace_name = self.parse_namespace_path()
        self.eat("LBRACE")
        global_variables = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated namespace block")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue

            pending_attributes = []
            while self.current_token[0] == "LBRACKET":
                pending_attributes.extend(self.parse_attribute_list())

            if (
                self.is_namespace_declaration_start()
                or self.is_using_declaration_start()
                or self.is_require_capability_declaration_start()
            ):
                self.skip_namespace_member_declaration()
                continue

            if (
                self.is_variable_declaration_start()
                and not self.is_func_keyword_declaration_start()
                and not self.is_function()
            ):
                declaration = self.parse_global_variable(attributes=pending_attributes)
                self.prefix_namespace_declaration_names(declaration, namespace_name)
                self.append_parsed_statement(global_variables, declaration)
                continue

            self.skip_namespace_member_declaration()

        self.eat("RBRACE")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        return global_variables

    def parse_namespace_path(self):
        parts = [self.current_token[1]]
        self.eat("IDENTIFIER")
        while True:
            if self.current_token[0] == "DOT":
                self.eat("DOT")
            elif (
                self.current_token[0] == "COLON"
                and self.pos + 1 < len(self.tokens)
                and self.tokens[self.pos + 1][0] == "COLON"
            ):
                self.eat("COLON")
                self.eat("COLON")
            else:
                break
            parts.append(self.current_token[1])
            self.eat("IDENTIFIER")
        return ".".join(parts)

    def prefix_namespace_declaration_names(self, declaration, namespace_name):
        for item in self.as_statement_list(declaration):
            variable = item.left if isinstance(item, AssignmentNode) else item
            if isinstance(variable, VariableNode):
                variable.name = f"{namespace_name}.{variable.name}"

    def skip_namespace_member_declaration(self):
        while self.current_token[0] not in {"RBRACE", "EOF"}:
            if self.current_token[0] == "LBRACE":
                self.skip_balanced_block()
                if self.current_token[0] == "SEMICOLON":
                    self.eat("SEMICOLON")
                return
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                return
            self.eat(self.current_token[0])

    def is_namespace_marker_macro_start(self):
        if self.current_token[0] != "IDENTIFIER":
            return False
        name = self.current_token[1]
        return name.startswith("BEGIN_NAMESPACE") or name.startswith("END_NAMESPACE")

    def is_top_level_macro_invocation_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1].isupper()
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "LPAREN"
        )

    def skip_top_level_macro_invocation(self):
        self.eat("IDENTIFIER")
        self.parse_balanced_parenthesized_tokens("top-level macro invocation")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")

    def is_require_capability_declaration_start(self):
        return self.current_token == ("IDENTIFIER", "__require_capability")

    def is_global_generic_value_param_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(self.pos)
        return current_pos < len(self.tokens) and self.tokens[current_pos] == (
            "IDENTIFIER",
            "__generic_value_param",
        )

    def is_using_declaration_start(self):
        return self.current_token == ("IDENTIFIER", "using")

    def skip_semicolon_terminated_declaration(self):
        while self.current_token[0] not in {"SEMICOLON", "EOF"}:
            self.eat(self.current_token[0])
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")

    def is_glsl_precision_declaration_start(self):
        return (
            self.current_token == ("IDENTIFIER", "precision")
            and self.pos + 2 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "IDENTIFIER"
            and self.tokens[self.pos + 1][1] in {"highp", "mediump", "lowp"}
            and self.tokens[self.pos + 2][0] in self.TYPE_NAME_TOKENS
        )

    def parse_glsl_precision_declaration(self):
        self.eat("IDENTIFIER")
        self.eat("IDENTIFIER")
        self.parse_type_name()
        self.eat("SEMICOLON")

    def is_standalone_layout_declaration_start(self):
        current_pos = self.pos
        saw_layout = False
        while current_pos < len(self.tokens):
            if self.is_layout_qualifier_at(current_pos):
                saw_layout = True
                current_pos = self.skip_layout_qualifier_tokens(current_pos)
                continue

            token_type, token_value = self.tokens[current_pos]
            if self.is_qualifier_token_at(current_pos) or (
                token_type == "IDENTIFIER"
                and token_value in self.STANDALONE_LAYOUT_DECLARATION_QUALIFIERS
            ):
                current_pos += 1
                continue

            break

        return (
            saw_layout
            and current_pos < len(self.tokens)
            and self.tokens[current_pos][0] == "SEMICOLON"
        )

    def skip_balanced_block(self):
        self.eat("LBRACE")
        depth = 1
        while depth:
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated namespace block")
            if self.current_token[0] == "LBRACE":
                depth += 1
            elif self.current_token[0] == "RBRACE":
                depth -= 1
            self.eat(self.current_token[0])

    def skip_declaration_prefix_tokens(self, current_pos, include_generic=False):
        while current_pos < len(self.tokens):
            if self.is_layout_qualifier_at(current_pos):
                current_pos = self.skip_layout_qualifier_tokens(current_pos)
                continue
            if self.is_declaration_annotation_at(current_pos):
                current_pos = self.skip_declaration_annotation_tokens(current_pos)
                continue
            if self.tokens[current_pos][0] == "LBRACKET":
                current_pos = self.skip_attribute_list_tokens(current_pos)
                continue
            if self.is_qualifier_token_at(current_pos):
                current_pos += 1
            elif include_generic and self.tokens[current_pos][0] == "GENERIC":
                current_pos += 1
            else:
                break
            if (
                include_generic
                and current_pos < len(self.tokens)
                and self.tokens[current_pos][0] == "LESS_THAN"
            ):
                current_pos = self.skip_generic_type_suffix_tokens(current_pos)
        return current_pos

    def is_leading_global_scope_at(self, index):
        return (
            index + 1 < len(self.tokens)
            and self.tokens[index][0] == "COLON"
            and self.tokens[index + 1][0] == "COLON"
        )

    def skip_leading_global_scope_tokens(self, current_pos):
        if self.is_leading_global_scope_at(current_pos):
            return current_pos + 2
        return current_pos

    def is_qualifier_token_at(self, index):
        token_type, token_value = self.tokens[index]
        return token_type in self.QUALIFIER_TOKENS or (
            token_type == "IDENTIFIER" and token_value in self.IDENTIFIER_QUALIFIERS
        )

    def is_layout_qualifier_at(self, index):
        return (
            index + 1 < len(self.tokens)
            and self.tokens[index] == ("IDENTIFIER", "layout")
            and self.tokens[index + 1][0] == "LPAREN"
        )

    def is_declaration_annotation_at(self, index):
        return (
            index < len(self.tokens)
            and self.tokens[index][0] == "IDENTIFIER"
            and self.tokens[index][1] in self.DECLARATION_ANNOTATION_PREFIXES
        )

    def skip_declaration_annotation_tokens(self, current_pos):
        current_pos += 1
        if current_pos < len(self.tokens) and self.tokens[current_pos][0] == "LPAREN":
            return self.skip_parenthesized_tokens_at(current_pos)
        return current_pos

    def skip_parenthesized_tokens_at(self, current_pos):
        depth = 0
        while current_pos < len(self.tokens):
            token_type = self.tokens[current_pos][0]
            if token_type == "EOF":
                raise SlangSyntaxError(
                    "Unterminated parenthesized declaration annotation"
                )
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    return current_pos + 1
            current_pos += 1
        raise SlangSyntaxError("Unterminated parenthesized declaration annotation")

    def skip_attribute_list_tokens(self, current_pos):
        depth = 0
        while current_pos < len(self.tokens):
            token_type = self.tokens[current_pos][0]
            if token_type == "EOF":
                raise SlangSyntaxError("Unterminated attribute list")
            if token_type == "LBRACKET":
                depth += 1
            elif token_type == "RBRACKET":
                depth -= 1
                if depth == 0:
                    return current_pos + 1
            current_pos += 1
        raise SlangSyntaxError("Unterminated attribute list")

    def skip_layout_qualifier_tokens(self, current_pos):
        current_pos += 1
        if current_pos >= len(self.tokens) or self.tokens[current_pos][0] != "LPAREN":
            return current_pos

        depth = 0
        while current_pos < len(self.tokens):
            token_type = self.tokens[current_pos][0]
            if token_type == "EOF":
                raise SlangSyntaxError("Unterminated layout qualifier")
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    return current_pos + 1
            current_pos += 1

        raise SlangSyntaxError("Unterminated layout qualifier")

    def peek_declaration_token_type(self):
        current_pos = self.skip_declaration_prefix_tokens(self.pos)
        if current_pos >= len(self.tokens):
            return "EOF"
        return self.tokens[current_pos][0]

    def is_generic_prefixed_typedef_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        return current_pos < len(self.tokens) and self.tokens[current_pos][0] in {
            "TYPEDEF",
            "TYPEALIAS",
        }

    def is_generic_prefixed_struct_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        return current_pos < len(
            self.tokens
        ) and self.is_struct_like_declaration_token_at(current_pos)

    def is_generic_prefixed_extension_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        return (
            current_pos < len(self.tokens)
            and self.tokens[current_pos][0] == "EXTENSION"
        )

    def is_class_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        return current_pos < len(self.tokens) and self.tokens[current_pos] == (
            "IDENTIFIER",
            "class",
        )

    def is_struct_like_declaration_token_at(self, index):
        return index < len(self.tokens) and (
            self.tokens[index][0] == "STRUCT"
            or self.tokens[index] == ("IDENTIFIER", "class")
        )

    def parse_qualifiers(self):
        qualifiers = []
        while (
            self.is_layout_qualifier_at(self.pos)
            or self.is_declaration_annotation_at(self.pos)
            or self.is_qualifier_token_at(self.pos)
        ):
            if self.is_layout_qualifier_at(self.pos):
                qualifiers.append(self.parse_layout_qualifier())
            elif self.is_declaration_annotation_at(self.pos):
                self.parse_declaration_annotation()
            else:
                qualifiers.append(self.current_token[1])
                self.eat(self.current_token[0])
        return qualifiers

    def parse_layout_qualifier(self):
        qualifier = [self.current_token[1]]
        self.eat("IDENTIFIER")
        qualifier.extend(self.parse_balanced_parenthesized_tokens("layout qualifier"))
        return "".join(qualifier)

    def parse_balanced_parenthesized_tokens(self, context):
        parts = []
        self.eat("LPAREN")
        parts.append("(")
        depth = 1
        while depth:
            token_type, token_value = self.current_token
            if token_type == "EOF":
                raise SlangSyntaxError(f"Unterminated {context}")
            if token_type == "LPAREN":
                depth += 1
                parts.append("(")
                self.eat("LPAREN")
                continue
            if token_type == "RPAREN":
                depth -= 1
                parts.append(")")
                self.eat("RPAREN")
                continue
            parts.append(str(token_value))
            self.eat(token_type)
        return parts

    def is_geometry_input_primitive_qualifier_at(self, index):
        return self.is_parameter_role_qualifier_at(
            index, self.GEOMETRY_INPUT_PRIMITIVE_QUALIFIERS
        )

    def is_mesh_output_parameter_qualifier_at(self, index):
        return self.is_parameter_role_qualifier_at(
            index, self.MESH_OUTPUT_PARAMETER_QUALIFIERS
        )

    def is_parameter_role_qualifier_at(self, index, qualifier_names):
        if index >= len(self.tokens):
            return False

        token_type, token_value = self.tokens[index]
        if token_type != "IDENTIFIER" or token_value not in qualifier_names:
            return False

        type_pos = index + 1
        if (
            type_pos >= len(self.tokens)
            or self.tokens[type_pos][0] not in self.TYPE_NAME_TOKENS
        ):
            return False

        name_pos = type_pos + 1
        if name_pos >= len(self.tokens):
            return False
        name_pos = self.skip_generic_type_suffix_tokens(name_pos)
        name_pos = self.skip_type_array_suffix_tokens(name_pos)
        name_pos = self.skip_pointer_declarator_tokens(name_pos)
        return name_pos < len(self.tokens) and self.tokens[name_pos][0] == "IDENTIFIER"

    REFERENCE_PARAMETER_MODIFIERS = {"ref", "constref"}

    def parse_parameter_qualifiers(self):
        qualifiers = self.parse_qualifiers()
        # ``ref T name`` and ``constref T name``: the modifier is followed by the type, not by a declarator end.
        while (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in self.REFERENCE_PARAMETER_MODIFIERS
            and self.tokens[self.pos + 1][0]
            not in {"COMMA", "RPAREN", "COLON", "EQUALS", "LBRACKET", "SEMICOLON"}
        ):
            qualifiers.append(self.current_token[1])
            self.eat("IDENTIFIER")
            qualifiers.extend(self.parse_qualifiers())
        while self.is_geometry_input_primitive_qualifier_at(self.pos):
            qualifiers.append(self.current_token[1])
            self.eat("IDENTIFIER")
        while self.is_mesh_output_parameter_qualifier_at(
            self.pos
        ) or self.is_parameter_role_qualifier_at(
            self.pos, self.MESH_PAYLOAD_PARAMETER_QUALIFIERS
        ):
            qualifiers.append(self.current_token[1])
            self.eat("IDENTIFIER")
        return qualifiers

    def parse_declaration_prefixes(self):
        qualifiers, is_generic, _ = self.parse_declaration_prefixes_with_generics()
        return qualifiers, is_generic

    def parse_declaration_prefixes_with_generics(self):
        """The qualifiers before a declaration, whether it is generic, and the parameters of its ``__generic<...>``."""
        qualifiers = []
        is_generic = False
        generic_parameters = None
        while (
            self.current_token[0] == "GENERIC"
            or self.is_layout_qualifier_at(self.pos)
            or self.is_declaration_annotation_at(self.pos)
            or self.current_token[0] == "LBRACKET"
            or self.is_qualifier_token_at(self.pos)
        ):
            if self.current_token[0] == "GENERIC":
                is_generic = True
                self.eat("GENERIC")
                if self.current_token[0] == "LESS_THAN":
                    generic_parameters = self.parse_generic_type_suffix()
            elif self.is_declaration_annotation_at(self.pos):
                self.parse_declaration_annotation()
            elif self.current_token[0] == "LBRACKET":
                self.parse_attribute_list()
            elif self.is_layout_qualifier_at(self.pos):
                qualifiers.append(self.parse_layout_qualifier())
            else:
                qualifiers.append(self.current_token[1])
                self.eat(self.current_token[0])
        return qualifiers, is_generic, generic_parameters

    def parse_declaration_annotation(self):
        self.eat("IDENTIFIER")
        if self.current_token[0] == "LPAREN":
            self.parse_balanced_parenthesized_tokens("declaration annotation")

    def skip_generic_type_suffix_tokens(self, current_pos):
        if self.tokens[current_pos][0] != "LESS_THAN":
            return current_pos

        depth = 0
        while self.tokens[current_pos][0] != "EOF":
            token_type = self.tokens[current_pos][0]
            if token_type == "LESS_THAN":
                depth += 1
            elif token_type == "GREATER_THAN":
                depth -= 1
                if depth == 0:
                    return current_pos + 1
            elif token_type == "BITWISE_SHIFT_RIGHT":
                depth -= 2
                if depth == 0:
                    return current_pos + 1
                if depth < 0:
                    raise SlangSyntaxError("Unterminated generic type suffix")
            current_pos += 1
        raise SlangSyntaxError("Unterminated generic type suffix")

    def skip_type_array_suffix_tokens(self, current_pos):
        while (
            current_pos < len(self.tokens) and self.tokens[current_pos][0] == "LBRACKET"
        ):
            depth = 0
            while (
                current_pos < len(self.tokens) and self.tokens[current_pos][0] != "EOF"
            ):
                token_type = self.tokens[current_pos][0]
                if token_type == "LBRACKET":
                    depth += 1
                elif token_type == "RBRACKET":
                    depth -= 1
                    if depth == 0:
                        current_pos += 1
                        break
                current_pos += 1
            else:
                raise SlangSyntaxError("Unterminated array type suffix")
        return current_pos

    def skip_qualified_type_suffix_tokens(self, current_pos):
        while current_pos < len(self.tokens):
            if self.tokens[current_pos][0] == "DOT":
                delimiter_width = 1
            elif (
                self.tokens[current_pos][0] == "COLON"
                and current_pos + 1 < len(self.tokens)
                and self.tokens[current_pos + 1][0] == "COLON"
            ):
                delimiter_width = 2
            else:
                break

            segment_pos = current_pos + delimiter_width
            if (
                segment_pos >= len(self.tokens)
                or self.tokens[segment_pos][0] not in self.TYPE_NAME_TOKENS
            ):
                break
            current_pos = self.skip_generic_type_suffix_tokens(segment_pos + 1)

        return current_pos

    def skip_pointer_declarator_tokens(self, current_pos):
        while (
            current_pos < len(self.tokens) and self.tokens[current_pos][0] == "MULTIPLY"
        ):
            current_pos += 1
        return current_pos

    def parse_attribute_list(self):
        attributes = []
        self.eat("LBRACKET")

        if self.current_token[0] == "LBRACKET":
            while self.current_token[0] == "LBRACKET":
                attributes.extend(self.parse_attribute_list())
            self.eat("RBRACKET")
            return attributes

        while self.current_token[0] != "RBRACKET":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated attribute list")

            if self.current_token[0] not in {"IDENTIFIER", "SHADER"}:
                self.eat(self.current_token[0])
                continue

            name = self.parse_attribute_name()
            arguments = []
            if self.current_token[0] == "LPAREN":
                arguments = self.parse_attribute_arguments()
            attributes.append({"name": name, "arguments": arguments})

            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
                continue

            # The comma between two attributes may be left out.
            while self.current_token[0] not in {
                "COMMA",
                "RBRACKET",
                "IDENTIFIER",
                "SHADER",
            }:
                if self.current_token[0] == "EOF":
                    raise SlangSyntaxError("Unterminated attribute list")
                self.eat(self.current_token[0])

        self.eat("RBRACKET")
        return attributes

    def parse_attribute_name(self):
        name_tokens = {"IDENTIFIER", "SHADER"}
        if self.current_token[0] not in name_tokens:
            raise SlangSyntaxError(
                f"Expected attribute name, got {self.current_token[0]}"
            )

        parts = [self.current_token[1]]
        self.eat(self.current_token[0])
        while (
            self.pos + 2 < len(self.tokens)
            and self.current_token[0] == "COLON"
            and self.tokens[self.pos + 1][0] == "COLON"
            and self.tokens[self.pos + 2][0] in name_tokens
        ):
            self.eat("COLON")
            self.eat("COLON")
            parts.append(self.current_token[1])
            self.eat(self.current_token[0])

        name = "::".join(parts)
        if name in {"push_constant", "shader_record"}:
            return f"vk::{name}"
        # Slang spells the attributes of the vk namespace with an underscore too.
        return f"vk::{name[3:]}" if name.startswith("vk_") else name

    def parse_attribute_arguments(self):
        arguments = []
        current_argument = []
        depth = 0

        self.eat("LPAREN")
        while not (self.current_token[0] == "RPAREN" and depth == 0):
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated attribute argument list")

            token_type, token_value = self.current_token
            if token_type == "COMMA" and depth == 0:
                arguments.append("".join(current_argument).strip())
                current_argument = []
                self.eat("COMMA")
                continue

            if token_type in {"LPAREN", "LBRACKET"}:
                depth += 1
            elif token_type in {"RPAREN", "RBRACKET"}:
                depth -= 1

            current_argument.append(str(token_value))
            self.eat(token_type)

        if current_argument:
            arguments.append("".join(current_argument).strip())
        self.eat("RPAREN")
        return arguments

    def get_numthreads_attribute(self, attributes):
        for attribute in attributes:
            if str(attribute.get("name", "")).lower() == "numthreads":
                arguments = attribute.get("arguments", [])
                if arguments:
                    normalized_arguments = list(arguments[:3])
                    while len(normalized_arguments) < 3:
                        normalized_arguments.append("1")
                    return tuple(normalized_arguments)
        return None

    def get_shader_attribute(self, attributes):
        for attribute in attributes:
            if str(attribute.get("name", "")).lower() == "shader":
                arguments = attribute.get("arguments", [])
                if arguments:
                    return str(arguments[0]).strip().strip("\"'")
        return None

    def filter_function_attributes(self, attributes):
        return [
            attribute
            for attribute in attributes
            if str(attribute.get("name", "")).lower() != "shader"
        ]

    def parse_type_name(self, allow_array_suffix=False):
        if self.is_leading_global_scope_at(self.pos):
            self.eat("COLON")
            self.eat("COLON")
        if (
            self.current_token == ("IDENTIFIER", "functype")
            and self.tokens[self.pos + 1][0] == "LPAREN"
        ):
            return self.parse_function_type()
        type_name = self.current_token[1]
        self.eat(self.current_token[0])
        if self.current_token[0] == "LESS_THAN":
            type_name += self.parse_generic_type_suffix()
            if "norm " in type_name and "StructuredBuffer" in type_name:
                # Only a texture or typed buffer stores normalized values; elsewhere the word says nothing.
                type_name = re.sub(r"\b[su]norm (?=\w)", "", type_name)
        type_name = handle_type(type_name + self.parse_qualified_type_suffix())
        if allow_array_suffix and self.current_token[0] == "LBRACKET":
            type_name += self.parse_type_array_suffixes()
        return type_name

    def parse_function_type(self):
        """``functype (int, float) -> bool`` as the interface a function of that type fulfils."""
        self.eat("IDENTIFIER")
        self.eat("LPAREN")
        types = [
            str(parameter.vtype) for parameter in self.parse_func_keyword_parameters()
        ]
        self.eat("RPAREN")
        self.eat("MINUS")
        self.eat("GREATER_THAN")
        return f"IFunc<{', '.join([self.parse_type_name(), *types])}>"

    def parse_qualified_type_suffix(self):
        suffix = ""
        while True:
            if self.current_token[0] == "DOT":
                delimiter = "."
                self.eat("DOT")
            elif (
                self.current_token[0] == "COLON"
                and self.pos + 1 < len(self.tokens)
                and self.tokens[self.pos + 1][0] == "COLON"
            ):
                delimiter = "::"
                self.eat("COLON")
                self.eat("COLON")
            else:
                break

            if self.current_token[0] not in self.TYPE_NAME_TOKENS:
                raise SlangSyntaxError(
                    f"Expected qualified type segment, got {self.current_token[0]}"
                )
            suffix += f"{delimiter}{self.current_token[1]}"
            self.eat(self.current_token[0])
            if self.current_token[0] == "LESS_THAN":
                suffix += self.parse_generic_type_suffix()

        return suffix

    def parse_type_array_suffixes(self):
        suffix = ""
        while self.current_token[0] == "LBRACKET":
            suffix += "["
            self.eat("LBRACKET")
            depth = 1
            while depth > 0:
                token_type, token_value = self.current_token
                if token_type == "EOF":
                    raise SlangSyntaxError("Unterminated array type suffix")
                if token_type == "LBRACKET":
                    depth += 1
                    suffix += "["
                    self.eat("LBRACKET")
                    continue
                if token_type == "RBRACKET":
                    depth -= 1
                    suffix += "]"
                    self.eat("RBRACKET")
                    continue
                suffix += str(token_value)
                self.eat(token_type)
        return suffix

    def parse_pointer_suffix(self):
        suffix = ""
        while self.current_token[0] == "MULTIPLY":
            suffix += "*"
            self.eat("MULTIPLY")
        return suffix

    def parse_generic_type_suffix(self):
        parts = ["<"]
        self.eat("LESS_THAN")
        depth = 1
        while depth > 0:
            token_type, token_value = self.current_token
            if token_type == "EOF":
                raise SlangSyntaxError("Unterminated generic type suffix")
            if token_type == "LESS_THAN":
                depth += 1
                parts.append("<")
            elif token_type == "GREATER_THAN":
                depth -= 1
                parts.append(">")
            elif token_type == "BITWISE_SHIFT_RIGHT":
                if depth < 2:
                    raise SlangSyntaxError("Unterminated generic type suffix")
                depth -= 2
                parts.append(">>")
            elif token_type == "COMMA":
                parts.append(", ")
            else:
                # Two words in a row, as in ``let N`` or ``each T``, keep a space between them.
                if re.fullmatch(r"\w+", parts[-1]) and re.fullmatch(
                    r"\w+", str(token_value)
                ):
                    parts.append(" ")
                parts.append(str(token_value))
            self.eat(token_type)
        return "".join(parts)

    def parse_register_annotation(self):
        if self.current_token[0] != "COLON":
            return None
        if (
            self.pos + 1 >= len(self.tokens)
            or self.tokens[self.pos + 1][0] != "REGISTER"
        ):
            return None

        self.eat("COLON")
        self.eat("REGISTER")
        self.eat("LPAREN")
        register_parts = []
        while self.current_token[0] != "RPAREN":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated register annotation")
            register_parts.append(str(self.current_token[1]))
            self.eat(self.current_token[0])
        self.eat("RPAREN")
        return "".join(register_parts)

    def parse_register_annotations(self):
        annotations = []
        while True:
            register_name = self.parse_register_annotation()
            if register_name is None:
                break
            annotations.append(register_name)
        return annotations

    def parse_semantic_annotations(self):
        annotations = []
        while self.current_token[0] == "COLON":
            self.eat("COLON")
            annotations.append(self.parse_semantic_annotation())
        if not annotations:
            return None
        return ":".join(annotations)

    def parse_semantic_annotation(self):
        if self.current_token[0] not in {"IDENTIFIER", "SHADER"}:
            raise SlangSyntaxError(
                f"Expected semantic name, got {self.current_token[0]}"
            )

        annotation = [str(self.current_token[1])]
        self.eat(self.current_token[0])
        if self.current_token[0] != "LPAREN":
            return "".join(annotation)

        depth = 0
        while self.current_token[0] != "EOF":
            token_type, token_value = self.current_token
            annotation.append(str(token_value))
            self.eat(token_type)
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    return "".join(annotation)

        raise SlangSyntaxError("Unterminated semantic argument list")

    def parse_array_suffixes(self):
        sizes = []
        while self.current_token[0] == "LBRACKET":
            self.eat("LBRACKET")
            if self.current_token[0] == "RBRACKET":
                sizes.append(None)
            else:
                sizes.append(self.parse_expression())
            self.eat("RBRACKET")
        return sizes

    def parse_cbuffer(self, attributes=None):
        attributes = attributes or []
        qualifiers = self.parse_qualifiers()
        buffer_token = self.current_token[0]
        if buffer_token not in {"CBUFFER", "TBUFFER"}:
            raise SlangSyntaxError(f"Expected buffer declaration, got {buffer_token}")
        buffer_kind = self.current_token[1]
        self.eat(buffer_token)
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        register_names = self.parse_register_annotations()
        register_name = register_names[0] if register_names else None
        self.eat("LBRACE")
        members = []
        while self.current_token[0] != "RBRACE":
            # A member may carry attributes, such as the [[vk::offset(N)]] of a push-constant block's member.
            member_attributes = []
            while self.current_token[0] == "LBRACKET":
                member_attributes.extend(self.parse_attribute_list())
            members.extend(
                self.parse_struct_field_members(attributes=member_attributes)
            )
        self.eat("RBRACE")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        node = StructNode(name, members)
        node.register = register_name
        node.registers = register_names
        node.attributes = attributes
        node.qualifiers = qualifiers
        node.buffer_kind = buffer_kind
        return node

    def is_glsl_interface_block_declaration_start(self, allowed_block_kinds=None):
        allowed_block_kinds = allowed_block_kinds or {"uniform", "buffer"}
        current_pos = self.pos
        block_kind = None
        while current_pos < len(self.tokens):
            if self.is_layout_qualifier_at(current_pos):
                current_pos = self.skip_layout_qualifier_tokens(current_pos)
                continue
            token_type, token_value = self.tokens[current_pos]
            if token_type == "IDENTIFIER" and token_value in allowed_block_kinds:
                block_kind = token_value
                current_pos += 1
                continue
            if self.is_qualifier_token_at(current_pos):
                current_pos += 1
                continue
            break

        if block_kind is None or current_pos + 1 >= len(self.tokens):
            return False
        if self.tokens[current_pos][0] not in self.TYPE_NAME_TOKENS:
            return False
        return self.tokens[current_pos + 1][0] == "LBRACE"

    def is_glsl_uniform_block_declaration_start(self):
        return self.is_glsl_interface_block_declaration_start({"uniform"})

    def parse_glsl_interface_block(self, attributes=None):
        attributes = attributes or []
        qualifiers = self.parse_qualifiers()
        block_kind = "uniform" if "uniform" in qualifiers else None
        if self.current_token == ("IDENTIFIER", "buffer"):
            block_kind = "buffer"
            qualifiers.append("buffer")
            self.eat("IDENTIFIER")
        name = self.parse_type_name()
        self.eat("LBRACE")
        members = []
        while self.current_token[0] != "RBRACE":
            members.extend(self.parse_struct_field_members())
        self.eat("RBRACE")

        instances = []
        while self.current_token[0] == "IDENTIFIER":
            instance_name = self.current_token[1]
            self.eat("IDENTIFIER")
            instances.append(
                VariableNode(
                    name,
                    instance_name,
                    qualifiers=qualifiers,
                    array_sizes=self.parse_array_suffixes(),
                    attributes=attributes,
                    glsl_block_kind=block_kind,
                )
            )
            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")

        node = StructNode(name, members)
        node.qualifiers = qualifiers
        node.attributes = attributes
        node.instances = instances
        node.glsl_block_kind = block_kind
        return node

    def parse_glsl_uniform_block(self, attributes=None):
        return self.parse_glsl_interface_block(attributes=attributes)

    def parse_global_variable(self, attributes=None):
        attributes = attributes or []
        qualifiers = self.parse_qualifiers()
        if self.is_current_modern_variable_declaration():
            return self.parse_modern_variable_declaration(
                qualifiers=qualifiers,
                attributes=attributes,
                allow_register=True,
                allow_semantic=True,
            )

        var_type = self.parse_type_name(allow_array_suffix=True)
        var_type += self.parse_pointer_suffix()
        declarations = []

        while True:
            var_name = self.current_token[1]
            self.eat("IDENTIFIER")
            array_sizes = self.parse_array_suffixes()
            register_names = self.parse_register_annotations()
            register_name = register_names[0] if register_names else None
            semantic = None
            if self.current_token[0] == "COLON":
                semantic = self.parse_semantic_annotations()
            variable = VariableNode(
                var_type,
                var_name,
                qualifiers=qualifiers,
                array_sizes=array_sizes,
                attributes=attributes,
                register=register_name,
                registers=register_names,
                semantic=semantic,
            )
            if self.current_token[0] == "EQUALS":
                op = self.current_token[1]
                self.eat("EQUALS")
                value = self.parse_expression()
                declarations.append(AssignmentNode(variable, value, op))
            else:
                declarations.append(variable)

            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        self.eat("SEMICOLON")
        if len(declarations) == 1:
            return declarations[0]
        return declarations

    def parse_global_generic_value_param(self, attributes=None):
        attributes = attributes or []
        qualifiers = self.parse_qualifiers()
        self.eat("IDENTIFIER")

        var_name = self.current_token[1]
        self.eat("IDENTIFIER")
        self.eat("COLON")

        var_type = self.parse_type_name(allow_array_suffix=True)
        var_type += self.parse_pointer_suffix()
        variable = VariableNode(
            var_type,
            var_name,
            qualifiers=qualifiers,
            attributes=attributes,
            array_sizes=[],
            storage_modifier="__generic_value_param",
        )

        if self.current_token[0] in self.ASSIGNMENT_TOKENS:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            declaration = AssignmentNode(variable, self.parse_expression(), op)
        else:
            declaration = variable

        self.eat("SEMICOLON")
        return declaration

    def parse_import(self):
        self.eat("IMPORT")
        module_path = self.parse_module_path()
        self.eat("SEMICOLON")
        return ImportNode(module_path)

    def parse_qualified_import(self):
        qualifiers = self.parse_qualifiers()
        node = self.parse_import()
        node.qualifiers = qualifiers
        return node

    def parse_include(self):
        self.eat("INCLUDE")
        include_path = self.parse_module_path(normalize_identifier_file_path=True)
        self.eat("SEMICOLON")
        return include_path

    def parse_qualified_include(self):
        self.parse_qualifiers()
        return self.parse_include()

    def parse_module_declaration(self):
        self.eat("MODULE")
        module_path = self.parse_module_path()
        self.eat("SEMICOLON")
        return module_path

    def parse_qualified_module_declaration(self):
        self.parse_qualifiers()
        return self.parse_module_declaration()

    def parse_implementing_declaration(self):
        self.eat("IMPLEMENTING")
        module_path = self.parse_module_path()
        self.eat("SEMICOLON")
        return module_path

    def parse_qualified_implementing_declaration(self):
        self.parse_qualifiers()
        return self.parse_implementing_declaration()

    def parse_module_path(
        self, allow_string=True, normalize_identifier_file_path=False
    ):
        if allow_string and self.current_token[0] == "STRING":
            module_path = self.current_token[1][1:-1]
            self.eat("STRING")
            return module_path

        parts = [self.current_token[1]]
        self.eat("IDENTIFIER")
        while self.current_token[0] == "DOT":
            self.eat("DOT")
            parts.append(self.current_token[1])
            self.eat("IDENTIFIER")
        module_path = ".".join(parts)
        if normalize_identifier_file_path:
            return self.normalize_identifier_file_path(module_path)
        return module_path

    def normalize_identifier_file_path(self, module_path):
        return module_path.replace(".", "/").replace("_", "-")

    def parse_export(self, attributes=None):
        self.eat("EXPORT")
        declaration_token = self.peek_declaration_token_type()
        if declaration_token == "INTERFACE":
            exported_item = self.parse_interface()
        elif (
            declaration_token == "STRUCT"
            or self.is_generic_prefixed_struct_declaration_start()
        ):
            exported_item = self.parse_struct()
        elif (
            declaration_token == "EXTENSION"
            or self.is_generic_prefixed_extension_declaration_start()
        ):
            exported_item = self.parse_extension()
        elif self.is_func_keyword_declaration_start():
            exported_item = self.parse_func_keyword_function(attributes=attributes)
        elif self.is_function():
            exported_item = self.parse_function(attributes=attributes)
        elif self.is_variable_declaration_start():
            exported_item = self.parse_global_variable(attributes=attributes)
        else:
            raise SlangSyntaxError(
                f"Expected export declaration, got {self.current_token[0]}"
            )
        return ExportNode(exported_item)

    def parse_interface(self):
        qualifiers = self.parse_qualifiers()
        self.eat("INTERFACE")
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        generic_parameters = None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
        conformances = self.parse_conformance_clause()
        generic_constraints = self.parse_generic_constraint_clauses()

        self.eat("LBRACE")
        methods = []
        associated_types = []
        properties = []
        value_requirements = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated interface declaration")
            pending_attributes = []
            while self.current_token[0] == "LBRACKET":
                pending_attributes.extend(self.parse_attribute_list())
            if self.current_token[0] == "RBRACE":
                break
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            declaration_token = self.peek_declaration_token_type()
            if declaration_token == "ASSOCIATEDTYPE":
                associated_types.append(self.parse_associated_type())
                continue
            if self.is_property_declaration_start():
                properties.append(
                    self.parse_property_member(attributes=pending_attributes)
                )
                continue
            if self.is_constructor():
                methods.append(
                    self.parse_constructor(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if self.is_subscript_declaration():
                methods.append(
                    self.parse_subscript_declaration(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if self.is_function():
                if self.is_func_keyword_declaration_start():
                    methods.append(
                        self.parse_func_keyword_function(
                            attributes=pending_attributes,
                            allow_signature=True,
                        )
                    )
                    continue
                methods.append(
                    self.parse_function(
                        attributes=pending_attributes, allow_signature=True
                    )
                )
                continue
            if self.is_variable_declaration_start():
                value_requirements.extend(
                    self.parse_struct_field_members(attributes=pending_attributes)
                )
                continue
            raise SlangSyntaxError(
                f"Unsupported interface member: {self.current_token[0]}"
            )
        self.eat("RBRACE")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        node = InterfaceNode(
            name,
            methods,
            generic_parameters=generic_parameters,
            associated_types=associated_types,
            properties=properties,
            value_requirements=value_requirements,
        )
        node.qualifiers = qualifiers
        node.conformances = conformances
        node.generic_constraints = generic_constraints
        return node

    def parse_struct(self):
        qualifiers, prefix_generic_parameters, prefix_generic_constraints = (
            self.parse_typedef_prefixes()
        )
        is_class = self.current_token == ("IDENTIFIER", "class")
        if is_class:
            self.eat("IDENTIFIER")
        else:
            self.eat("STRUCT")
        # ``struct [raypayload] Payload``: shader model 6.7's payload marker, which the access qualifiers of the
        # members carry for CrossGL (as the HLSL importer reads it).
        struct_attributes = []
        while self.current_token[0] == "LBRACKET":
            struct_attributes.extend(self.parse_attribute_list())
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        generic_parameters = prefix_generic_parameters
        generic_parameters_from_prefix = prefix_generic_parameters is not None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
        conformances = self.parse_conformance_clause()
        generic_constraints = prefix_generic_constraints
        generic_constraints.extend(self.parse_generic_constraint_clauses())
        if self.current_token[0] == "EQUALS":
            # ``export struct Foo : IFoo = Impl;`` names the structure another module's ``extern`` one stands for.
            self.eat("EQUALS")
            node = TypedefNode(self.parse_type_name(), name)
            self.eat("SEMICOLON")
            return node
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            node = StructNode(name, [])
            node.methods = []
            node.typedefs = []
            node.enums = []
            node.structs = []
            node.generic_parameters = generic_parameters
            node.generic_parameters_from_prefix = generic_parameters_from_prefix
            node.generic_constraints = generic_constraints
            node.conformances = conformances
            node.qualifiers = qualifiers
            node.is_class = is_class
            node.is_forward_declaration = True
            return node

        self.eat("LBRACE")
        members = []
        methods = []
        typedefs = []
        enums = []
        structs = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated struct declaration")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            pending_attributes = []
            while self.current_token[0] == "LBRACKET":
                pending_attributes.extend(self.parse_attribute_list())
            if self.current_token[0] == "RBRACE":
                break
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            declaration_token = self.peek_declaration_token_type()
            if (
                declaration_token in {
                    "TYPEDEF",
                    "TYPEALIAS",
                }
                or self.is_generic_prefixed_typedef_declaration_start()
            ):
                typedefs.append(self.parse_typedef())
                continue
            if declaration_token == "ENUM":
                enum = self.parse_enum(pending_attributes)
                if enum.name is None:
                    members.extend(enumerator_members(enum))
                else:
                    enums.append(enum)
                continue
            if (
                declaration_token == "STRUCT"
                or self.is_class_declaration_start()
                or self.is_generic_prefixed_struct_declaration_start()
            ):
                structs.append(self.parse_struct())
                continue
            if self.is_constructor():
                methods.append(
                    self.parse_constructor(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if self.is_subscript_declaration():
                methods.append(
                    self.parse_subscript_declaration(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if self.is_function():
                if self.is_func_keyword_declaration_start():
                    methods.append(
                        self.parse_func_keyword_function(
                            attributes=pending_attributes,
                            allow_signature=True,
                        )
                    )
                    continue
                methods.append(
                    self.parse_function(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if self.is_property_declaration_start():
                members.append(
                    self.parse_property_member(attributes=pending_attributes)
                )
                continue
            members.extend(
                self.parse_struct_field_members(attributes=pending_attributes)
            )
        self.eat("RBRACE")
        node = StructNode(name, members)
        node.methods = methods
        node.typedefs = typedefs
        node.enums = enums
        node.structs = structs
        node.generic_parameters = generic_parameters
        node.generic_parameters_from_prefix = generic_parameters_from_prefix
        node.generic_constraints = generic_constraints
        node.conformances = conformances
        node.qualifiers = qualifiers
        node.is_class = is_class
        node.is_forward_declaration = False
        node.variable_declarations = []

        if self.is_struct_trailing_variable_declaration_start():
            node.variable_declarations = (
                self.parse_struct_trailing_variable_declarations(
                    name,
                    qualifiers=qualifiers,
                )
            )
        elif self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")

        return node

    def is_struct_trailing_variable_declaration_start(self):
        if self.current_token[0] not in self.CONTEXTUAL_IDENTIFIER_TOKENS:
            return False
        if self.pos + 1 >= len(self.tokens):
            return False
        return self.tokens[self.pos + 1][0] in self.DECLARATION_FOLLOW_TOKENS

    def parse_struct_trailing_variable_declarations(
        self,
        struct_type,
        qualifiers=None,
        attributes=None,
    ):
        declarations = []
        qualifiers = qualifiers or []
        attributes = attributes or []

        while True:
            name = self.parse_contextual_identifier()
            variable = VariableNode(
                struct_type,
                name,
                qualifiers=qualifiers,
                attributes=attributes,
                array_sizes=self.parse_array_suffixes(),
            )

            register_names = self.parse_register_annotations()
            if register_names:
                variable.register = register_names[0]
                variable.registers = register_names

            if self.current_token[0] == "COLON":
                variable.semantic = self.parse_semantic_annotations()

            if self.current_token[0] in self.ASSIGNMENT_TOKENS:
                op = self.current_token[1]
                self.eat(self.current_token[0])
                declarations.append(
                    AssignmentNode(variable, self.parse_expression(), op)
                )
            else:
                declarations.append(variable)

            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        self.eat("SEMICOLON")
        return declarations

    def parse_struct_field_members(self, attributes=None):
        attributes = attributes or []
        members = []
        qualifiers = self.parse_qualifiers()
        if self.is_current_modern_variable_declaration():
            return [
                self.parse_modern_variable_declaration(
                    qualifiers=qualifiers,
                    attributes=attributes,
                    allow_semantic=True,
                    field_initializer_as_value=True,
                )
            ]

        vtype = self.parse_type_name(allow_array_suffix=True)
        vtype += self.parse_pointer_suffix()
        while True:
            var_name = self.current_token[1]
            self.eat("IDENTIFIER")
            array_sizes = self.parse_array_suffixes()
            semantic = None
            bit_width = None
            if self.current_token[0] == "COLON":
                if self.is_numeric_bitfield_width_start():
                    bit_width = self.parse_bitfield_width()
                else:
                    semantic = self.parse_semantic_annotations()
            value = None
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                value = self.parse_expression()
            member = VariableNode(
                vtype,
                var_name,
                value=value,
                qualifiers=qualifiers,
                attributes=attributes,
                array_sizes=array_sizes,
                semantic=semantic,
            )
            member.bit_width = bit_width
            members.append(member)
            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")
        self.eat("SEMICOLON")
        return members

    def is_numeric_bitfield_width_start(self):
        return (
            self.current_token[0] == "COLON"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] in {"NUMBER", "FLOAT_NUMBER"}
        )

    def parse_bitfield_width(self):
        self.eat("COLON")
        return self.parse_expression()

    def is_property_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(self.pos)
        return current_pos < len(self.tokens) and self.tokens[current_pos] == (
            "IDENTIFIER",
            "property",
        )

    def parse_property_member(self, attributes=None):
        attributes = attributes or []
        qualifiers = self.parse_qualifiers()
        self.eat("IDENTIFIER")
        vtype, name, array_sizes = self.parse_property_declarator()
        semantic = None
        if self.current_token[0] == "COLON":
            semantic = self.parse_semantic_annotations()

        accessors = {}
        self.setter_parameter = None
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        else:
            accessors = self.parse_accessor_block("property accessor")

        return VariableNode(
            vtype,
            name,
            qualifiers=qualifiers,
            attributes=attributes,
            array_sizes=array_sizes,
            semantic=semantic,
            is_property=True,
            property_accessors=accessors,
            setter_parameter=self.setter_parameter,
        )

    def parse_property_declarator(self):
        if self.is_name_first_property_declarator_start():
            name = self.current_token[1]
            self.eat("IDENTIFIER")
            array_sizes = self.parse_array_suffixes()
            self.eat("COLON")
            vtype = self.parse_type_name(allow_array_suffix=True)
            vtype += self.parse_pointer_suffix()
            return vtype, name, array_sizes

        vtype = self.parse_type_name(allow_array_suffix=True)
        vtype += self.parse_pointer_suffix()
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        array_sizes = self.parse_array_suffixes()
        return vtype, name, array_sizes

    def is_name_first_property_declarator_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "COLON"
        )

    def is_subscript_declaration(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        if current_pos + 1 >= len(self.tokens) or self.tokens[current_pos] != (
            "IDENTIFIER",
            "__subscript",
        ):
            return False

        next_pos = current_pos + 1
        if self.tokens[next_pos][0] == "LESS_THAN":
            next_pos = self.skip_generic_type_suffix_tokens(next_pos)
        return next_pos < len(self.tokens) and self.tokens[next_pos][0] == "LPAREN"

    def parse_subscript_declaration(self, attributes=None, allow_signature=False):
        attributes = attributes or []
        qualifiers, is_generic = self.parse_declaration_prefixes()
        slang_name = self.current_token[1]
        self.eat("IDENTIFIER")
        generic_parameters = None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
            is_generic = True
        self.eat("LPAREN")
        params = self.parse_parameters()
        self.eat("RPAREN")

        if not (
            self.current_token[0] == "MINUS"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "GREATER_THAN"
        ):
            raise SlangSyntaxError("Expected __subscript result type")
        self.eat("MINUS")
        self.eat("GREATER_THAN")
        return_type = self.parse_type_name(allow_array_suffix=True)
        return_type += self.parse_pointer_suffix()

        generic_constraints = self.parse_generic_constraint_clauses()
        self.setter_parameter = None
        accessors = self.parse_accessor_block("subscript accessor")
        body = accessors.get("get", [])
        is_declaration = allow_signature and all(
            not accessor_body for accessor_body in accessors.values()
        )

        node = FunctionNode(
            return_type,
            "operator[]",
            params,
            body,
            qualifiers=qualifiers,
            is_generic=is_generic,
            generic_parameters=generic_parameters,
            generic_constraints=generic_constraints,
            is_declaration=is_declaration,
            attributes=attributes,
        )
        node.slang_name = slang_name
        node.is_subscript = True
        node.property_accessors = accessors
        node.setter_parameter = self.setter_parameter
        return node

    def parse_accessor_block(self, context):
        accessors = {}
        self.eat("LBRACE")
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError(f"Unterminated {context}")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            while self.current_token[0] == "LBRACKET":
                self.parse_attribute_list()
            if self.current_token[0] == "RBRACE":
                break
            accessor_name = self.current_token[1]
            self.eat(self.current_token[0])
            if self.current_token[0] == "LPAREN":
                start = self.pos
                self.parse_balanced_parenthesized_tokens(context)
                names = [
                    text
                    for kind, text in self.tokens[start : self.pos]
                    if kind == "IDENTIFIER"
                ]
                if accessor_name == "set" and names:
                    # ``set(int value)`` names the stored value itself.
                    self.setter_parameter = names[-1]
            if self.current_token[0] == "LBRACE":
                accessors[accessor_name] = self.parse_block()
            elif self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                accessors[accessor_name] = []
            else:
                raise SlangSyntaxError(
                    f"Expected {context} body, got {self.current_token[0]}"
                )
        self.eat("RBRACE")
        return accessors

    def is_constructor(self):
        current_pos = self.skip_declaration_prefix_tokens(
            self.pos, include_generic=True
        )
        if current_pos + 1 >= len(self.tokens):
            return False
        if self.tokens[current_pos] != ("IDENTIFIER", "__init"):
            return False
        next_pos = current_pos + 1
        if self.tokens[next_pos][0] == "LESS_THAN":
            next_pos = self.skip_generic_type_suffix_tokens(next_pos)
        return next_pos < len(self.tokens) and self.tokens[next_pos][0] == "LPAREN"

    def parse_constructor(self, attributes=None, allow_signature=False):
        attributes = attributes or []
        qualifiers, is_generic = self.parse_declaration_prefixes()
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        generic_parameters = None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
            is_generic = True
        self.eat("LPAREN")
        params = self.parse_parameters()
        self.eat("RPAREN")
        generic_constraints = self.parse_generic_constraint_clauses()

        if self.current_token[0] == "SEMICOLON":
            if not allow_signature:
                raise SlangSyntaxError("Expected constructor body, got SEMICOLON")
            self.eat("SEMICOLON")
            body = []
            is_declaration = True
        else:
            body = self.parse_block()
            is_declaration = False

        node = FunctionNode(
            "void",
            name,
            params,
            body,
            qualifiers=qualifiers,
            is_generic=is_generic,
            generic_constraints=generic_constraints,
            is_declaration=is_declaration,
            attributes=attributes,
        )
        node.generic_parameters = generic_parameters
        return node

    def parse_func_keyword_function(
        self, shader_type=None, attributes=None, allow_signature=False
    ):
        attributes = attributes or []
        shader_type = shader_type or self.get_shader_attribute(attributes)
        attributes = self.filter_function_attributes(attributes)
        qualifiers, is_generic = self.parse_declaration_prefixes()
        self.eat("IDENTIFIER")
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        generic_parameters = None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
            is_generic = True

        self.eat("LPAREN")
        params = self.parse_func_keyword_parameters()
        self.eat("RPAREN")
        throws = self.parse_throws_clause()

        return_type = "void"
        if self.current_token[0] == "MINUS" and (
            self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "GREATER_THAN"
        ):
            self.eat("MINUS")
            self.eat("GREATER_THAN")
            return_type = self.parse_type_name(allow_array_suffix=True)
            return_type += self.parse_pointer_suffix()

        generic_constraints = self.parse_generic_constraint_clauses()
        semantic = None
        if self.current_token[0] == "COLON":
            semantic = self.parse_semantic_annotations()
        generic_constraints.extend(self.parse_generic_constraint_clauses())

        if self.current_token[0] == "SEMICOLON":
            if not allow_signature:
                raise SlangSyntaxError("Expected function body, got SEMICOLON")
            self.eat("SEMICOLON")
            body = []
            is_declaration = True
        else:
            body = self.parse_block()
            is_declaration = False

        return FunctionNode(
            return_type,
            name,
            params,
            body,
            qualifiers=qualifiers,
            qualifier=shader_type,
            semantic=semantic,
            is_generic=is_generic,
            generic_parameters=generic_parameters,
            generic_constraints=generic_constraints,
            is_declaration=is_declaration,
            attributes=attributes,
            numthreads=self.get_numthreads_attribute(attributes),
            throws=throws,
        )

    def parse_func_keyword_parameters(self):
        params = []
        if self.current_token[0] == "VOID" and self.tokens[self.pos + 1][0] == "RPAREN":
            self.eat("VOID")
            return params

        while self.current_token[0] != "RPAREN":
            attributes = []
            while self.current_token[0] == "LBRACKET":
                attributes.extend(self.parse_attribute_list())
            qualifiers = self.parse_parameter_qualifiers()
            (
                vtype,
                name,
                name_first_qualifiers,
            ) = self.parse_func_keyword_parameter_declarator()
            qualifiers.extend(name_first_qualifiers)
            array_sizes = self.parse_array_suffixes()
            default_value = None
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                default_value = self.parse_expression()
            semantic = None
            if self.current_token[0] == "COLON":
                semantic = self.parse_semantic_annotations()
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                default_value = self.parse_expression()
            params.append(
                VariableNode(
                    vtype,
                    name,
                    qualifiers=qualifiers,
                    attributes=attributes,
                    semantic=semantic,
                    array_sizes=array_sizes,
                    value=default_value,
                )
            )
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
        return params

    def parse_func_keyword_parameter_declarator(self):
        if self.is_func_keyword_name_first_parameter_start():
            name = self.current_token[1]
            self.eat("IDENTIFIER")
            self.eat("COLON")
            qualifiers = self.parse_parameter_qualifiers()
            vtype = self.parse_type_name(allow_array_suffix=True)
            vtype += self.parse_pointer_suffix()
            return vtype, name, qualifiers

        vtype = self.parse_type_name(allow_array_suffix=True)
        vtype += self.parse_pointer_suffix()
        name = ""
        if self.current_token[0] == "IDENTIFIER":
            name = self.current_token[1]
            self.eat("IDENTIFIER")
        if name and self.current_token[0] == "IDENTIFIER":
            vtype += f" {self.current_token[1]}"
            self.eat("IDENTIFIER")
        return vtype, name, []

    def is_func_keyword_name_first_parameter_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "COLON"
            and not (
                self.pos + 2 < len(self.tokens)
                and self.tokens[self.pos + 2][0] == "COLON"
            )
        )

    def parse_extension(self):
        qualifiers, prefix_generic_parameters, prefix_generic_constraints = (
            self.parse_typedef_prefixes()
        )
        self.eat("EXTENSION")
        generic_parameters = prefix_generic_parameters
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
        extended_type = self.parse_type_name()
        conformances = self.parse_conformance_clause()
        generic_constraints = prefix_generic_constraints
        generic_constraints.extend(self.parse_generic_constraint_clauses())
        self.eat("LBRACE")
        methods = []
        typedefs = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated extension declaration")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            pending_attributes = []
            while self.current_token[0] == "LBRACKET":
                pending_attributes.extend(self.parse_attribute_list())
            if self.current_token[0] == "RBRACE":
                break
            declaration_token = self.peek_declaration_token_type()
            if declaration_token in {"TYPEDEF", "TYPEALIAS"}:
                typedefs.append(self.parse_typedef())
                continue
            if self.is_constructor():
                methods.append(
                    self.parse_constructor(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            if not self.is_function():
                raise SlangSyntaxError(
                    f"Unsupported extension member: {self.current_token[0]}"
                )
            if self.is_func_keyword_declaration_start():
                methods.append(
                    self.parse_func_keyword_function(
                        attributes=pending_attributes,
                        allow_signature=True,
                    )
                )
                continue
            methods.append(
                self.parse_function(attributes=pending_attributes, allow_signature=True)
            )
        self.eat("RBRACE")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        node = ExtensionNode(extended_type, methods, conformances=conformances)
        node.qualifiers = qualifiers
        node.typedefs = typedefs
        node.generic_parameters = generic_parameters
        node.generic_constraints = generic_constraints
        node.is_generic = generic_parameters is not None
        return node

    def parse_conformance_clause(self):
        conformances = []
        if self.current_token[0] != "COLON":
            return conformances

        self.eat("COLON")
        while True:
            conformances.append(self.parse_type_name())
            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")
        return conformances

    def parse_enum(self, attributes=None):
        flags = any(
            str(attribute.get("name", "")).lower() == "flags"
            for attribute in attributes or []
        )
        qualifiers = self.parse_qualifiers()
        self.eat("ENUM")
        enum_kind = None
        if self.current_token == ("IDENTIFIER", "class"):
            enum_kind = "class"
            self.eat("IDENTIFIER")
        name = None
        if enum_kind or self.current_token[0] not in {"LBRACE", "COLON"}:
            name = self.current_token[1]
            self.eat("IDENTIFIER")
        generic_parameters = None
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
        underlying_type = None
        if self.current_token[0] == "COLON":
            self.eat("COLON")
            underlying_type = self.parse_type_name(allow_array_suffix=True)
            underlying_type += self.parse_pointer_suffix()
        self.eat("LBRACE")
        members = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated enum declaration")
            member_name = self.current_token[1]
            self.eat("IDENTIFIER")
            member_value = None
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                member_value = self.parse_expression()
            elif flags:
                # ``[Flags]`` gives each member twice the value of the one before it.
                member_value = self.next_flag(name, members)
            members.append((member_name, member_value))
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
            elif self.current_token[0] != "RBRACE":
                raise SlangSyntaxError(
                    f"Expected comma or closing brace in enum, got {self.current_token[0]}"
                )
        self.eat("RBRACE")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        enum = EnumNode(name, members)
        enum.kind = enum_kind
        enum.generic_parameters = generic_parameters
        enum.underlying_type = underlying_type
        enum.qualifiers = qualifiers
        return enum

    def next_flag(self, name, members):
        if not members:
            return "1"
        previous = str(members[-1][1])
        if not previous.isdigit():
            raise SlangSyntaxError(
                f"[Flags] enumeration '{name}' needs a value for each member after one with a computed value"
            )
        return str(int(previous) * 2 or 1)

    def parse_typedef(self):
        qualifiers, prefix_generic_parameters, generic_constraints = (
            self.parse_typedef_prefixes()
        )
        if self.current_token[0] == "TYPEDEF":
            self.eat("TYPEDEF")
            original_type = self.parse_type_name(allow_array_suffix=True)
            original_type += self.parse_pointer_suffix()
            new_type = self.current_token[1]
            self.eat("IDENTIFIER")
            # C's declarator form, ``typedef float Triple[3];``, names an array type as ``float[3]`` does.
            if self.current_token[0] == "LBRACKET":
                original_type += self.parse_type_array_suffixes()
        else:
            self.eat("TYPEALIAS")
            new_type = self.current_token[1]
            self.eat("IDENTIFIER")
            if self.current_token[0] == "LESS_THAN":
                new_type += self.parse_generic_type_suffix()
            elif prefix_generic_parameters:
                new_type += prefix_generic_parameters
            self.eat("EQUALS")
            original_type = self.parse_type_name(allow_array_suffix=True)
            original_type += self.parse_pointer_suffix()
        self.eat("SEMICOLON")
        node = TypedefNode(original_type, new_type)
        node.qualifiers = qualifiers
        node.generic_constraints = generic_constraints
        return node

    def parse_typedef_prefixes(self):
        qualifiers = []
        generic_parameters = None
        generic_constraints = []
        while (
            self.current_token[0] == "GENERIC"
            or self.is_layout_qualifier_at(self.pos)
            or self.is_declaration_annotation_at(self.pos)
            or self.is_qualifier_token_at(self.pos)
        ):
            if self.current_token[0] == "GENERIC":
                self.eat("GENERIC")
                if self.current_token[0] == "LESS_THAN":
                    generic_parameters, generic_constraints = (
                        self.parse_generic_parameter_prefix()
                    )
            elif self.is_layout_qualifier_at(self.pos):
                qualifiers.append(self.parse_layout_qualifier())
            elif self.is_declaration_annotation_at(self.pos):
                self.parse_declaration_annotation()
            else:
                qualifiers.append(self.current_token[1])
                self.eat(self.current_token[0])
        return qualifiers, generic_parameters, generic_constraints

    def parse_generic_parameter_prefix(self):
        parameters = []
        constraints = []
        current_parameter = []
        self.eat("LESS_THAN")
        depth = 1
        while depth > 0:
            token_type, token_value = self.current_token
            if token_type == "EOF":
                raise SlangSyntaxError("Unterminated generic parameter prefix")
            if token_type == "LESS_THAN":
                depth += 1
                current_parameter.append((token_type, token_value))
            elif token_type == "GREATER_THAN":
                depth -= 1
                if depth == 0:
                    self.append_generic_parameter_prefix(
                        parameters, constraints, current_parameter
                    )
                    self.eat("GREATER_THAN")
                    break
                current_parameter.append((token_type, token_value))
            elif token_type == "COMMA" and depth == 1:
                self.append_generic_parameter_prefix(
                    parameters, constraints, current_parameter
                )
                current_parameter = []
            else:
                current_parameter.append((token_type, token_value))
            self.eat(token_type)
        if not parameters:
            return None, constraints
        return f"<{', '.join(parameters)}>", constraints

    def append_generic_parameter_prefix(self, parameters, constraints, tokens):
        parameter = self.generic_parameter_prefix_name(tokens)
        if parameter:
            parameters.append(parameter)
        constraint = self.generic_parameter_prefix_constraint(parameter, tokens)
        if constraint:
            constraints.append(constraint)

    def generic_parameter_prefix_name(self, tokens):
        significant = [
            (token_type, token_value)
            for token_type, token_value in tokens
            if token_type not in {"COMMENT_SINGLE", "COMMENT_MULTI"}
        ]
        if not significant:
            return None
        first_type, first_value = significant[0]
        if (
            first_type in self.TYPE_NAME_TOKENS
            and len(significant) > 1
            and significant[1][0] == "IDENTIFIER"
        ):
            return significant[1][1]
        if first_type == "IDENTIFIER" and first_value in {"let", "type", "typename"}:
            if len(significant) > 1 and significant[1][0] == "IDENTIFIER":
                return significant[1][1]
        if first_type == "IDENTIFIER":
            return first_value
        return None

    def generic_parameter_prefix_constraint(self, parameter, tokens):
        if not parameter:
            return None
        for index, (token_type, _) in enumerate(tokens):
            if token_type != "COLON":
                continue
            constraint_parts = []
            for constraint_type, constraint_value in tokens[index + 1 :]:
                if constraint_type in {"COMMENT_SINGLE", "COMMENT_MULTI"}:
                    continue
                constraint_parts.append(str(constraint_value))
            if not constraint_parts:
                return None
            return GenericConstraintNode(parameter, "".join(constraint_parts))
        return None

    def parse_associated_type(self):
        qualifiers = self.parse_qualifiers()
        self.eat("ASSOCIATEDTYPE")
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        constraint_type = None
        target_type = None
        if self.current_token[0] == "COLON":
            self.eat("COLON")
            constraint_type = self.parse_type_name()
        if self.current_token[0] == "EQUALS":
            self.eat("EQUALS")
            target_type = self.parse_type_name(allow_array_suffix=True)
            target_type += self.parse_pointer_suffix()
        self.eat("SEMICOLON")
        return AssociatedTypeNode(
            name,
            constraint_type=constraint_type,
            target_type=target_type,
            qualifiers=qualifiers,
        )

    def parse_function(self, shader_type=None, attributes=None, allow_signature=False):
        if self.is_function_extension_declaration_start():
            return self.parse_function_extension(
                shader_type=shader_type,
                attributes=attributes,
                allow_signature=allow_signature,
            )

        attributes = attributes or []
        shader_type = shader_type or self.get_shader_attribute(attributes)
        attributes = self.filter_function_attributes(attributes)
        qualifiers, is_generic, generic_parameters = (
            self.parse_declaration_prefixes_with_generics()
        )
        return_type = self.parse_type_name(allow_array_suffix=True)
        return_type += self.parse_pointer_suffix()
        name = self.parse_function_name()
        if self.current_token[0] == "LESS_THAN":
            generic_parameters = self.parse_generic_type_suffix()
            is_generic = True
        self.eat("LPAREN")
        params = self.parse_parameters()
        self.eat("RPAREN")
        throws = self.parse_throws_clause()
        generic_constraints = self.parse_generic_constraint_clauses()
        semantic = None
        if self.current_token[0] == "COLON":
            semantic = self.parse_semantic_annotations()
        generic_constraints.extend(self.parse_generic_constraint_clauses())
        if self.current_token[0] == "SEMICOLON":
            if not allow_signature:
                raise SlangSyntaxError("Expected function body, got SEMICOLON")
            self.eat("SEMICOLON")
            body = []
            is_declaration = True
        else:
            body = self.parse_block()
            is_declaration = False
        return FunctionNode(
            return_type,
            name,
            params,
            body,
            qualifiers=qualifiers,
            qualifier=shader_type,
            semantic=semantic,
            is_generic=is_generic,
            generic_parameters=generic_parameters,
            generic_constraints=generic_constraints,
            is_declaration=is_declaration,
            attributes=attributes,
            numthreads=self.get_numthreads_attribute(attributes),
            throws=throws,
        )

    def parse_throws_clause(self):
        """The error type of ``throws E`` after a parameter list, or ``None``."""
        if self.current_token != ("IDENTIFIER", "throws"):
            return None
        self.eat("IDENTIFIER")
        return self.parse_type_name()

    def parse_function_extension(
        self, shader_type=None, attributes=None, allow_signature=False
    ):
        attributes = attributes or []
        shader_type = shader_type or self.get_shader_attribute(attributes)
        attributes = self.filter_function_attributes(attributes)
        qualifiers, is_generic, generic_parameters = (
            self.parse_function_extension_prefixes()
        )
        name = self.parse_function_extension_name()
        self.eat("LPAREN")
        params = self.parse_parameters()
        self.eat("RPAREN")
        throws = self.parse_throws_clause()
        self.eat("MINUS")
        self.eat("GREATER_THAN")
        return_type = self.parse_type_name(allow_array_suffix=True)
        return_type += self.parse_pointer_suffix()
        generic_constraints = self.parse_generic_constraint_clauses()
        if self.current_token[0] == "SEMICOLON":
            if not allow_signature:
                raise SlangSyntaxError("Expected function body, got SEMICOLON")
            self.eat("SEMICOLON")
            body = []
            is_declaration = True
        else:
            body = self.parse_block()
            is_declaration = False
        return FunctionNode(
            return_type,
            name,
            params,
            body,
            qualifiers=qualifiers,
            qualifier=shader_type,
            semantic=None,
            is_generic=is_generic,
            generic_parameters=generic_parameters,
            generic_constraints=generic_constraints,
            is_declaration=is_declaration,
            attributes=attributes,
            numthreads=self.get_numthreads_attribute(attributes),
            throws=throws,
        )

    def parse_function_extension_prefixes(self):
        qualifiers = []
        is_generic = False
        generic_parameters = None
        while self.current_token[0] == "GENERIC" or self.is_qualifier_token_at(
            self.pos
        ):
            if self.current_token[0] == "GENERIC":
                is_generic = True
                self.eat("GENERIC")
                if self.current_token[0] == "LESS_THAN":
                    generic_parameters = self.parse_generic_type_suffix()
                continue

            qualifier = self.current_token[1]
            qualifiers.append(qualifier)
            self.eat(self.current_token[0])
            if qualifier == "__func_extension" and self.current_token[0] == "LESS_THAN":
                is_generic = True
                generic_parameters = self.parse_generic_type_suffix()

        return qualifiers, is_generic, generic_parameters

    def parse_function_extension_name(self):
        extension_name = self.current_token[1]
        self.eat("IDENTIFIER")
        self.eat("LPAREN")
        target_name = self.parse_function_extension_target_name()
        self.eat("RPAREN")
        return f"{extension_name}({target_name})"

    def parse_function_extension_target_name(self):
        tokens = []
        depth = 0
        while self.current_token[0] != "EOF":
            token_type, token_value = self.current_token
            if token_type == "RPAREN" and depth == 0:
                break
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
            tokens.append(str(token_value))
            self.eat(token_type)

        if not tokens:
            raise SlangSyntaxError("Expected function extension target")
        return "".join(tokens)

    def parse_function_name(self):
        if self.current_token == ("IDENTIFIER", "operator"):
            return self.parse_operator_function_name()

        name = self.current_token[1]
        self.eat("IDENTIFIER")
        return name

    def parse_operator_function_name(self):
        self.eat("IDENTIFIER")

        if (
            self.current_token[0] == "LPAREN"
            and self.pos + 2 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "RPAREN"
            and self.tokens[self.pos + 2][0] == "LPAREN"
        ):
            self.eat("LPAREN")
            self.eat("RPAREN")
            return "operator()"

        if (
            self.current_token[0] == "LBRACKET"
            and self.pos + 2 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "RBRACKET"
            and self.tokens[self.pos + 2][0] == "LPAREN"
        ):
            self.eat("LBRACKET")
            self.eat("RBRACKET")
            return "operator[]"

        if self.current_token[0] in self.OPERATOR_SYMBOL_TOKENS:
            operator_name = f"operator{self.current_token[1]}"
            self.eat(self.current_token[0])
            return operator_name

        return "operator"

    def parse_generic_constraints(self):
        constraints = []
        self.eat("WHERE")
        previous_parameter = None
        previous_relation = None
        while True:
            if self.current_token[0] != "IDENTIFIER":
                raise SlangSyntaxError(
                    f"Expected generic parameter name, got {self.current_token[0]}"
                )
            if self.current_token[1] in ("countof", "nonempty"):
                # What a pack's length must be is checked by slangc and says nothing about the code to write.
                self.skip_pack_length_constraint()
                if self.current_token[0] != "COMMA":
                    break
                self.eat("COMMA")
                continue
            optional = self.current_token == ("IDENTIFIER", "optional")
            if optional:
                self.eat("IDENTIFIER")
            parameter = self.parse_type_name()
            if self.current_token[0] == "COLON":
                self.eat("COLON")
                # ``T is I`` in the body asks whether the type meets an optional constraint.
                relation = "optional" if optional else ":"
                constraint_type = self.parse_type_name()
            elif self.current_token[0] == "EQUAL":
                self.eat("EQUAL")
                relation = "=="
                constraint_type = self.parse_type_name()
            elif self.current_token[0] == "LPAREN":
                constraint_type = self.parse_generic_conversion_constraint_operand()
                relation = "coerce"
                if self.current_token[0] == "IDENTIFIER" and self.current_token[1] in {
                    "explicit",
                    "implicit",
                }:
                    relation = self.current_token[1]
                    self.eat("IDENTIFIER")
            elif previous_relation in (":", "optional"):
                constraint_type = parameter
                parameter = previous_parameter
                relation = previous_relation
            else:
                raise SlangSyntaxError(
                    "Only simple generic conformance and equality constraints are supported"
                )
            constraint = GenericConstraintNode(parameter, constraint_type)
            constraint.relation = relation
            constraints.append(constraint)
            previous_parameter = parameter
            previous_relation = relation
            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")
        return constraints

    def skip_pack_length_constraint(self):
        depth = 0
        while self.current_token[0] != "EOF":
            kind = self.current_token[0]
            if depth == 0 and kind in {"LBRACE", "WHERE", "SEMICOLON", "COMMA"}:
                return
            depth += {"LPAREN": 1, "RPAREN": -1}.get(kind, 0)
            self.eat(kind)

    def parse_generic_conversion_constraint_operand(self):
        parts = self.parse_balanced_parenthesized_tokens(
            "generic conversion constraint"
        )
        operand = "".join(parts)
        if operand.startswith("(") and operand.endswith(")"):
            return operand[1:-1]
        return operand

    def parse_generic_constraint_clauses(self):
        constraints = []
        while self.current_token[0] == "WHERE":
            constraints.extend(self.parse_generic_constraints())
        return constraints

    def parse_parameters(self):
        params = []
        if self.current_token[0] == "VOID" and self.tokens[self.pos + 1][0] == "RPAREN":
            self.eat("VOID")
            return params

        while self.current_token[0] != "RPAREN":
            struct_def = ""
            attributes = []
            while self.current_token[0] == "LBRACKET":
                attributes.extend(self.parse_attribute_list())
            qualifiers = self.parse_parameter_qualifiers()
            vtype = self.parse_type_name(allow_array_suffix=True)
            vtype += self.parse_pointer_suffix()
            name = ""
            if self.current_token[0] == "IDENTIFIER":
                name = self.current_token[1]
                self.eat("IDENTIFIER")
            array_sizes = self.parse_array_suffixes()
            semantic = None
            if name and self.current_token[0] == "IDENTIFIER":
                struct_def = f" {self.current_token[1]}"
                self.eat("IDENTIFIER")
            default_value = None
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                default_value = self.parse_expression()
            register_names = self.parse_register_annotations()
            register_name = register_names[0] if register_names else None
            if self.current_token[0] == "COLON":
                semantic = self.parse_semantic_annotations()
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                default_value = self.parse_expression()
            params.append(
                VariableNode(
                    vtype + struct_def,
                    name,
                    qualifiers=qualifiers,
                    attributes=attributes,
                    semantic=semantic,
                    array_sizes=array_sizes,
                    value=default_value,
                    register=register_name,
                    registers=register_names,
                )
            )
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
        return params

    def parse_block(self):
        statements = []
        self.eat("LBRACE")
        while self.current_token[0] != "RBRACE":
            self.append_parsed_statement(statements, self.parse_statement())
        self.eat("RBRACE")
        return statements

    def parse_statement_or_block(self):
        if self.current_token[0] == "LBRACE":
            return self.parse_block()
        return self.as_statement_list(self.parse_statement())

    def as_statement_list(self, statement):
        if isinstance(statement, list):
            return statement
        return [statement]

    def append_parsed_statement(self, statements, statement):
        statements.extend(self.as_statement_list(statement))

    def parse_statement(self):
        if self.current_token[0] == "LBRACKET":
            attributes = self.parse_attribute_list()
            hint = source_loop_attribute(attributes)
            statement = self.parse_statement()
            for attribute in attributes:
                if attribute["name"] in ("MaxIters", "ForceUnroll") and isinstance(
                    statement, (ForNode, WhileNode, DoWhileNode)
                ):
                    statement.max_iters = (attribute["arguments"] or [None])[0]
            return hinted_loop(hint, statement) if hint else statement

        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return []
        if self.current_token[0] == "LBRACE":
            # A nested compound statement keeps its scope: a declaration in it may reuse an outer or sibling name.
            return BlockNode(self.parse_block())
        if self.current_token == ("IDENTIFIER", "throw") and self.tokens[self.pos + 1][
            0
        ] not in {"EQUALS", "DOT", "LBRACKET", "SEMICOLON"}:
            self.eat("IDENTIFIER")
            value = self.parse_expression()
            self.eat("SEMICOLON")
            return ThrowNode(value)
        if self.current_token[0] == "DOLLAR" and self.tokens[self.pos + 1][0] == "FOR":
            return self.parse_compile_time_for()
        if self.is_try_expression_start():
            return self.parse_expression_statement()
        if self.is_labeled_statement_start():
            return self.parse_labeled_statement()
        if self.is_anonymous_struct_variable_declaration_start():
            return self.parse_anonymous_struct_variable_declaration()
        if (
            self.current_token[0] == "STRUCT"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "IDENTIFIER"
        ):
            return self.parse_block_struct_declaration()
        if self.current_token[0] in {"TYPEDEF", "TYPEALIAS"}:
            return self.parse_typedef()
        if self.current_token == ("IDENTIFIER", "defer"):
            return self.parse_defer_statement()
        if self.current_token == ("IDENTIFIER", "__target_switch"):
            return self.parse_target_switch_statement()
        if self.current_token == ("IDENTIFIER", "__stage_switch"):
            return StageSwitchNode(self.parse_target_switch_statement().arms)
        if self.is_variable_declaration_start():
            return self.parse_variable_declaration_or_assignment()
        if self.current_token[0] == "IDENTIFIER" and self.tokens[self.pos + 1][0] in {
            "LPAREN",
            "LBRACKET",
            "DOT",
            "COLON",
        }:
            return self.parse_expression_statement()
        elif self.current_token[0] == "IF":
            return self.parse_if_statement()
        elif self.current_token[0] == "FOR":
            return self.parse_for_statement()
        elif self.current_token[0] == "WHILE":
            return self.parse_while_statement()
        elif self.current_token[0] == "DO":
            return self.parse_do_while_statement()
        elif self.current_token[0] == "SWITCH":
            return self.parse_switch_statement()
        elif self.current_token[0] == "RETURN":
            return self.parse_return_statement()
        elif self.current_token[0] == "BREAK":
            return self.parse_break_statement()
        elif self.current_token[0] == "CONTINUE":
            return self.parse_continue_statement()
        elif self.current_token[0] == "DISCARD":
            return self.parse_discard_statement()
        else:
            return self.parse_expression_statement()

    def is_labeled_statement_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "COLON"
            and not (
                self.pos + 2 < len(self.tokens)
                and self.tokens[self.pos + 2][0] == "COLON"
            )
        )

    def parse_labeled_statement(self):
        label = self.current_token[1]
        self.eat("IDENTIFIER")
        self.eat("COLON")
        statement = self.parse_statement()
        return self.attach_statement_label(statement, label)

    def attach_statement_label(self, statement, label):
        if isinstance(statement, list):
            if statement:
                setattr(statement[0], "label", label)
            return statement
        setattr(statement, "label", label)
        return statement

    def parse_defer_statement(self):
        self.eat("IDENTIFIER")
        body = self.parse_statement_or_block()
        return DeferNode(body)

    def parse_target_switch_statement(self):
        """``__target_switch { case a: case b: ... default: ... }`` (:mod:`.slang_target_switch`)."""
        self.eat("IDENTIFIER")
        self.eat("LBRACE")
        arms = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated __target_switch statement")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            labels = []
            while self.current_token[0] in {"CASE", "DEFAULT"}:
                labels.append(self.parse_target_switch_label())
            if not labels:
                raise SlangSyntaxError(
                    f"Expected __target_switch arm, got {self.current_token[0]}"
                )
            arms.append((labels, self.parse_target_switch_arm()))
        self.eat("RBRACE")
        return TargetSwitchNode(arms)

    def parse_target_switch_label(self):
        label = []
        while self.current_token[0] not in {"COLON", "EOF"}:
            label.append(str(self.current_token[1]))
            self.eat(self.current_token[0])
        if self.current_token[0] == "EOF":
            raise SlangSyntaxError("Unterminated __target_switch case label")
        self.eat("COLON")
        return "".join(label[1:] if label[0] == "case" else label)

    def parse_target_switch_arm(self):
        """The statements of an arm, or ``None`` when it holds something only its own target can read."""
        start = self.pos
        self.skip_target_switch_arm_body()
        end = self.pos
        self.pos, self.current_token = start, self.tokens[start]
        statements = []
        try:
            while self.pos < end:
                if self.current_token[0] == "SEMICOLON":
                    self.eat("SEMICOLON")
                    continue
                if self.current_token[0] == "BREAK":
                    break
                self.append_parsed_statement(statements, self.parse_statement())
        except (SlangSyntaxError, SlangImportRefused):
            statements = None
        self.pos, self.current_token = end, self.tokens[end]
        return statements if has_counterparts(statements) else None

    def skip_target_switch_arm_body(self):
        brace_depth = 0
        paren_depth = 0
        bracket_depth = 0
        while self.current_token[0] != "EOF":
            token_type = self.current_token[0]
            if (
                brace_depth == 0
                and paren_depth == 0
                and bracket_depth == 0
                and token_type in {"CASE", "DEFAULT", "RBRACE"}
            ):
                return

            if token_type == "LBRACE":
                brace_depth += 1
            elif token_type == "RBRACE":
                if brace_depth == 0:
                    return
                brace_depth -= 1
            elif token_type == "LPAREN":
                paren_depth += 1
            elif token_type == "RPAREN" and paren_depth > 0:
                paren_depth -= 1
            elif token_type == "LBRACKET":
                bracket_depth += 1
            elif token_type == "RBRACKET" and bracket_depth > 0:
                bracket_depth -= 1
            self.eat(token_type)

        raise SlangSyntaxError("Unterminated __target_switch arm")

    def is_variable_declaration_start(self):
        current_pos = self.skip_declaration_prefix_tokens(self.pos)
        if current_pos >= len(self.tokens):
            return False

        current_pos = self.skip_leading_global_scope_tokens(current_pos)
        if current_pos >= len(self.tokens):
            return False

        token_type = self.tokens[current_pos][0]
        if token_type not in (
            self.DECLARATION_TYPE_TOKENS | self.RESOURCE_TYPE_TOKENS | {"IDENTIFIER"}
        ):
            return False
        if token_type == "IDENTIFIER" and self.tokens[current_pos + 1][0] not in (
            self.CONTEXTUAL_IDENTIFIER_TOKENS
            | {
                "LBRACKET",
                "LESS_THAN",
                "MULTIPLY",
                "DOT",
                "COLON",
            }
        ):
            return False

        next_pos = self.skip_generic_type_suffix_tokens(current_pos + 1)
        next_pos = self.skip_qualified_type_suffix_tokens(next_pos)
        next_pos = self.skip_type_array_suffix_tokens(next_pos)
        next_pos = self.skip_pointer_declarator_tokens(next_pos)
        if (
            next_pos >= len(self.tokens)
            or self.tokens[next_pos][0] not in self.CONTEXTUAL_IDENTIFIER_TOKENS
        ):
            return False

        follow_pos = self.skip_type_array_suffix_tokens(next_pos + 1)
        return (
            follow_pos < len(self.tokens)
            and self.tokens[follow_pos][0] in self.DECLARATION_FOLLOW_TOKENS
        )

    def is_anonymous_struct_variable_declaration_start(self):
        return (
            self.current_token[0] == "STRUCT"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "LBRACE"
        )

    def parse_anonymous_struct_variable_declaration(self):
        self.eat("STRUCT")
        struct_name = self.next_anonymous_struct_name()
        self.eat("LBRACE")
        members = []
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated anonymous struct declaration")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue
            members.extend(self.parse_struct_field_members())
        self.eat("RBRACE")

        declarations = []
        while True:
            name = self.parse_contextual_identifier()
            variable = VariableNode(
                struct_name,
                name,
                array_sizes=self.parse_array_suffixes(),
            )
            if self.current_token[0] in self.ASSIGNMENT_TOKENS:
                op = self.current_token[1]
                self.eat(self.current_token[0])
                declarations.append(
                    AssignmentNode(variable, self.parse_expression(), op)
                )
            else:
                declarations.append(variable)

            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        self.eat("SEMICOLON")
        struct = StructNode(struct_name, members)
        struct.is_anonymous = True
        struct.is_local_declaration = True
        return [struct, *declarations]

    def parse_block_struct_declaration(self):
        """Parse ``struct Name { ... } [declarators];`` in a function body.

        The structure stays in the block (``is_block_declaration``) and its declarators follow it as statements.
        """
        struct = self.parse_struct()
        struct.is_block_declaration = True
        declarations = list(getattr(struct, "variable_declarations", None) or [])
        struct.variable_declarations = []
        return [struct, *declarations]

    def next_anonymous_struct_name(self):
        name = f"SLANG_anonymous_{self.anonymous_struct_counter}"
        self.anonymous_struct_counter += 1
        return name

    def parse_variable_declaration_or_assignment(self):
        qualifiers = self.parse_qualifiers()
        if self.is_current_modern_variable_declaration():
            return self.parse_modern_variable_declaration(qualifiers=qualifiers)

        var_type = self.parse_type_name(allow_array_suffix=True)
        var_type += self.parse_pointer_suffix()
        declarations = []

        while True:
            name = self.parse_contextual_identifier()
            array_sizes = self.parse_array_suffixes()
            variable = VariableNode(
                var_type,
                name,
                qualifiers=qualifiers,
                array_sizes=array_sizes,
            )

            if self.current_token[0] in self.ASSIGNMENT_TOKENS:
                op = self.current_token[1]
                self.eat(self.current_token[0])
                value = self.parse_expression()
                declarations.append(AssignmentNode(variable, value, op))
            else:
                declarations.append(variable)

            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            if len(declarations) == 1:
                return declarations[0]
            return declarations

        raise SlangSyntaxError(
            f"Unexpected token in declaration: {self.current_token[0]}"
        )

    def is_current_modern_variable_declaration(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in self.MODERN_VARIABLE_KEYWORDS
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "IDENTIFIER"
        )

    def parse_modern_variable_declaration(
        self,
        qualifiers=None,
        attributes=None,
        allow_register=False,
        allow_semantic=False,
        field_initializer_as_value=False,
    ):
        qualifiers = qualifiers or []
        attributes = attributes or []
        storage_modifier = self.current_token[1]
        self.eat("IDENTIFIER")

        name = self.current_token[1]
        self.eat("IDENTIFIER")
        array_sizes = self.parse_array_suffixes()

        if self.current_token[0] == "COLON":
            self.eat("COLON")
            var_type = self.parse_type_name(allow_array_suffix=True)
            var_type += self.parse_pointer_suffix()
        else:
            var_type = storage_modifier

        register_names = []
        register_name = None
        if allow_register:
            register_names = self.parse_register_annotations()
            register_name = register_names[0] if register_names else None

        semantic = None
        if allow_semantic and self.current_token[0] == "COLON":
            semantic = self.parse_semantic_annotations()

        variable = VariableNode(
            var_type,
            name,
            qualifiers=qualifiers,
            attributes=attributes,
            array_sizes=array_sizes,
            register=register_name,
            registers=register_names,
            semantic=semantic,
            storage_modifier=storage_modifier,
        )

        if self.current_token[0] in self.ASSIGNMENT_TOKENS:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            value = self.parse_expression()
            if field_initializer_as_value:
                variable.value = value
                declaration = variable
            else:
                declaration = AssignmentNode(variable, value, op)
        else:
            declaration = variable

        self.eat("SEMICOLON")
        return declaration

    def parse_if_statement(self):
        self.eat("IF")
        self.eat("LPAREN")
        if_binding = self.parse_optional_if_binding()
        if if_binding is not None:
            condition = VariableNode("", if_binding.left.name)
        else:
            condition = self.parse_expression()
        self.eat("RPAREN")
        if_body = self.parse_statement_or_block()
        else_body = None
        if self.current_token[0] == "ELSE":
            self.eat("ELSE")
            else_body = self.parse_statement_or_block()
        elif self.current_token[0] == "ELSE_IF":
            else_body = self.parse_else_if_statement()
        node = IfNode(condition, if_body, else_body)
        if if_binding is not None:
            node.if_binding = if_binding
        return node

    def parse_optional_if_binding(self):
        if not (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in self.MODERN_VARIABLE_KEYWORDS
            and self.pos + 2 < len(self.tokens)
            and self.tokens[self.pos + 1][0] in self.CONTEXTUAL_IDENTIFIER_TOKENS
            and self.tokens[self.pos + 2][0] in self.ASSIGNMENT_TOKENS
        ):
            return None

        binding_type = self.current_token[1]
        self.eat("IDENTIFIER")
        name = self.parse_contextual_identifier()
        op = self.current_token[1]
        self.eat(self.current_token[0])
        return AssignmentNode(
            VariableNode(binding_type, name), self.parse_expression(), op
        )

    def parse_else_if_statement(self):
        self.eat("ELSE_IF")
        self.eat("LPAREN")
        condition = self.parse_expression()
        self.eat("RPAREN")
        if_body = self.parse_statement_or_block()
        else_body = None
        if self.current_token[0] == "ELSE":
            self.eat("ELSE")
            else_body = self.parse_statement_or_block()
        elif self.current_token[0] == "ELSE_IF":
            else_body = self.parse_else_if_statement()
        return IfNode(condition, if_body, else_body)

    def parse_for_statement(self):
        self.eat("FOR")
        self.eat("LPAREN")

        init = self.parse_for_initializer()

        condition = self.parse_for_condition()

        update = self.parse_for_update()
        self.eat("RPAREN")

        body = self.parse_statement_or_block()

        return ForNode(init, condition, update, body)

    def parse_compile_time_for(self):
        """``$for (i in Range(0, 3)) body``, which repeats its body with ``i`` as a constant, as a loop."""
        self.eat("DOLLAR")
        self.eat("FOR")
        self.eat("LPAREN")
        name = self.current_token[1]
        self.eat("IDENTIFIER")
        if self.current_token[1] != "in":
            raise SlangSyntaxError(f"Expected 'in', got {self.current_token[0]}")
        self.eat(self.current_token[0])
        if self.current_token != ("IDENTIFIER", "Range"):
            raise SlangSyntaxError(f"Expected 'Range', got {self.current_token[1]}")
        limits = self.parse_expression()
        self.eat("RPAREN")
        body = self.parse_statement_or_block()
        first, last = limits.args if len(limits.args) == 2 else ("0", limits.args[0])
        return ForNode(
            AssignmentNode(VariableNode("int", name), first),
            BinaryOpNode(VariableNode("", name), "<", last),
            UnaryOpNode("PRE_INCREMENT", VariableNode("", name)),
            body,
        )

    def parse_for_initializer(self):
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return None

        if self.is_variable_declaration_start():
            return self.parse_variable_declaration_or_assignment()

        init = self.parse_expression()
        self.eat("SEMICOLON")
        return init

    def parse_for_condition(self):
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return None

        condition = self.parse_expression()
        self.eat("SEMICOLON")
        return condition

    def parse_for_update(self):
        if self.current_token[0] == "RPAREN":
            return None
        updates = [self.parse_expression()]
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            updates.append(self.parse_expression())
        return updates if len(updates) > 1 else updates[0]

    def parse_while_statement(self):
        self.eat("WHILE")
        self.eat("LPAREN")
        condition = self.parse_expression()
        self.eat("RPAREN")
        body = self.parse_statement_or_block()
        return WhileNode(condition, body)

    def parse_do_while_statement(self):
        self.eat("DO")
        body = self.parse_statement_or_block()
        if self.current_token == ("IDENTIFIER", "catch"):
            return DoCatchNode(body, self.parse_catch_clauses())
        self.eat("WHILE")
        self.eat("LPAREN")
        condition = self.parse_expression()
        self.eat("RPAREN")
        self.eat("SEMICOLON")
        return DoWhileNode(body, condition)

    def parse_catch_clauses(self):
        handlers = []
        while self.current_token == ("IDENTIFIER", "catch"):
            self.eat("IDENTIFIER")
            error_type = name = None
            if self.current_token[0] == "LPAREN":
                self.eat("LPAREN")
                if self.tokens[self.pos + 1][0] == "COLON":
                    name = self.current_token[1]
                    self.eat("IDENTIFIER")
                    self.eat("COLON")
                    error_type = self.parse_type_name()
                else:
                    error_type = self.parse_type_name()
                    name = self.current_token[1]
                    self.eat("IDENTIFIER")
                self.eat("RPAREN")
            handlers.append(
                CatchNode(error_type, name, self.parse_statement_or_block())
            )
        return handlers

    def is_try_expression_start(self):
        """Whether ``try`` stands before a call here, rather than naming something of the program."""
        return self.current_token == ("IDENTIFIER", "try") and (
            self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "IDENTIFIER"
        )

    def parse_switch_statement(self):
        self.eat("SWITCH")
        self.eat("LPAREN")
        expression = self.parse_expression()
        self.eat("RPAREN")
        self.eat("LBRACE")

        cases = []
        ordered_cases = []
        unlabeled_statements = []
        default_case = None
        seen_default = False
        while self.current_token[0] != "RBRACE":
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                continue

            if self.current_token[0] == "CASE":
                self.eat("CASE")
                value = self.parse_expression()
                self.eat("COLON")
                body = []
                while self.current_token[0] not in {"CASE", "DEFAULT", "RBRACE"}:
                    if self.current_token[0] == "SEMICOLON":
                        self.eat("SEMICOLON")
                        continue
                    self.append_parsed_statement(body, self.parse_statement())
                case = CaseNode(value, body)
                cases.append(case)
                ordered_cases.append(case)
                continue

            if self.current_token[0] == "DEFAULT":
                if seen_default:
                    raise SlangSyntaxError("duplicate default label in switch")
                seen_default = True
                self.eat("DEFAULT")
                self.eat("COLON")
                default_case = []
                while self.current_token[0] not in {"CASE", "RBRACE"}:
                    if self.current_token[0] == "SEMICOLON":
                        self.eat("SEMICOLON")
                        continue
                    self.append_parsed_statement(default_case, self.parse_statement())
                ordered_cases.append(CaseNode(None, default_case))
                continue

            self.append_parsed_statement(unlabeled_statements, self.parse_statement())

        self.eat("RBRACE")
        switch = SwitchNode(expression, cases, default_case)
        switch.ordered_cases = ordered_cases
        switch.unlabeled_statements = unlabeled_statements
        return switch

    def parse_return_statement(self):
        self.eat("RETURN")
        value = None
        if self.current_token[0] != "SEMICOLON":
            value = self.parse_comma_expression()
        self.eat("SEMICOLON")
        return ReturnNode(value)

    def parse_comma_expression(self):
        expressions = [self.parse_expression()]
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            expressions.append(self.parse_expression())
        if len(expressions) == 1:
            return expressions[0]
        return ParenthesizedCommaNode(expressions)

    def parse_break_statement(self):
        self.eat("BREAK")
        target_label = None
        if self.current_token[0] == "IDENTIFIER":
            target_label = self.current_token[1]
            self.eat("IDENTIFIER")
        self.eat("SEMICOLON")
        return BreakNode(target_label=target_label)

    def parse_continue_statement(self):
        self.eat("CONTINUE")
        target_label = None
        if self.current_token[0] == "IDENTIFIER":
            target_label = self.current_token[1]
            self.eat("IDENTIFIER")
        self.eat("SEMICOLON")
        return ContinueNode(target_label=target_label)

    def parse_discard_statement(self):
        self.eat("DISCARD")
        self.eat("SEMICOLON")
        return DiscardNode()

    def parse_expression_statement(self):
        expressions = [self.parse_expression()]
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            expressions.append(self.parse_expression())
        self.eat("SEMICOLON")
        return expressions if len(expressions) > 1 else expressions[0]

    def parse_expression(self):
        return self.parse_assignment()

    def parse_assignment(self):
        left = self.parse_ternary()
        if self.current_token[0] in self.ASSIGNMENT_TOKENS:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_assignment()
            return AssignmentNode(left, right, op)
        return left

    def parse_ternary(self):
        left = self.parse_logical_or()
        if self.current_token[0] == "QUESTION":
            self.eat("QUESTION")
            true_expr = self.parse_expression()
            self.eat("COLON")
            false_expr = self.parse_expression()
            left = TernaryOpNode(left, true_expr, false_expr)
        return left

    def parse_logical_or(self):
        left = self.parse_logical_and()
        while self.current_token[0] == "OR":
            op = self.current_token[1]
            self.eat("OR")
            right = self.parse_logical_and()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_logical_and(self):
        left = self.parse_bitwise_or()
        while self.current_token[0] == "AND":
            op = self.current_token[1]
            self.eat("AND")
            right = self.parse_bitwise_or()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_bitwise_or(self):
        left = self.parse_bitwise_xor()
        while self.current_token[0] == "BITWISE_OR":
            op = self.current_token[1]
            self.eat("BITWISE_OR")
            right = self.parse_bitwise_xor()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_bitwise_xor(self):
        left = self.parse_bitwise_and()
        while self.current_token[0] == "BITWISE_XOR":
            op = self.current_token[1]
            self.eat("BITWISE_XOR")
            right = self.parse_bitwise_and()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_bitwise_and(self):
        left = self.parse_equality()
        while self.current_token[0] == "BITWISE_AND":
            op = self.current_token[1]
            self.eat("BITWISE_AND")
            right = self.parse_equality()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_equality(self):
        left = self.parse_relational()
        while self.current_token[0] in ["EQUAL", "NOT_EQUAL"]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_relational()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_relational(self):
        left = self.parse_shift()
        while self.current_token[0] in {
            "LESS_THAN",
            "GREATER_THAN",
            "LESS_EQUAL",
            "GREATER_EQUAL",
        } or self.current_token in {("IDENTIFIER", "is"), ("IDENTIFIER", "as")}:
            if self.current_token[0] == "IDENTIFIER":
                op = self.current_token[1]
                self.eat("IDENTIFIER")
                right = self.parse_type_name()
            else:
                op = self.current_token[1]
                self.eat(self.current_token[0])
                right = self.parse_shift()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_shift(self):
        left = self.parse_additive()
        while self.current_token[0] in ["BITWISE_SHIFT_LEFT", "BITWISE_SHIFT_RIGHT"]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_additive()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_additive(self):
        left = self.parse_multiplicative()
        while self.current_token[0] in ["PLUS", "MINUS"]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_multiplicative()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_multiplicative(self):
        left = self.parse_unary()
        while self.current_token[0] in ["MULTIPLY", "DIVIDE", "MOD"]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_unary()
            left = BinaryOpNode(left, op, right)
        return left

    def parse_unary(self):
        if self.current_token[0] == "INCREMENT":
            self.eat("INCREMENT")
            return UnaryOpNode("PRE_INCREMENT", self.parse_unary())
        if self.current_token[0] == "DECREMENT":
            self.eat("DECREMENT")
            return UnaryOpNode("PRE_DECREMENT", self.parse_unary())
        if self.current_token[0] in [
            "PLUS",
            "MINUS",
            "BITWISE_NOT",
            "BITWISE_AND",
            "NOT",
        ]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            operand = self.parse_unary()
            return UnaryOpNode(op, operand)
        if self.current_token[0] == "MULTIPLY":
            op = self.current_token[1]
            self.eat("MULTIPLY")
            operand = self.parse_unary()
            return UnaryOpNode(op, operand)
        if self.current_token[0] == "IDENTIFIER":
            following = self.tokens[self.pos + 1][0]
            if self.current_token[1] == "spirv_asm" and following == "LBRACE":
                return parse_spirv_assembly(self)
            if self.current_token[1] == "new" and following == "IDENTIFIER":
                self.eat("IDENTIFIER")
                name = self.parse_type_name()
                made = NewNode(name, self.parse_call_arguments())
                return self.parse_postfix_suffixes(made)
        if self.current_token == ("IDENTIFIER", "no_diff"):
            # In front of a call it only allows a function without a derivative.
            self.eat("IDENTIFIER")
            node = self.parse_unary()
            if isinstance(node, ArrayAccessNode):
                return FunctionCallNode("detach", [node])
            node.is_constant = True
            return node
        if self.is_try_expression_start():
            self.eat("IDENTIFIER")
            return TryNode(self.parse_unary())
        if (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in self.EXPRESSION_PACK_MARKER_IDENTIFIERS
        ):
            kind = self.current_token[1]
            self.eat("IDENTIFIER")
            # ``expand`` repeats the whole expression after it, ``each`` belongs to one operand.
            return PackNode(
                kind,
                self.parse_assignment() if kind == "expand" else self.parse_unary(),
            )
        if self.current_token[0] == "LPAREN" and self.is_c_style_cast_start():
            return self.parse_c_style_cast()
        return self.parse_primary()

    def is_c_style_cast_start(self):
        if self.current_token[0] != "LPAREN":
            return False

        type_pos = self.pos + 1
        if type_pos >= len(self.tokens):
            return False

        token_type, token_value = self.tokens[type_pos]
        if token_type == "IDENTIFIER":
            is_builtin_identifier_type = token_value in self.BUILTIN_IDENTIFIER_TYPES
            is_generic_identifier_type = self.tokens[type_pos + 1][0] == "LESS_THAN"
            if not is_builtin_identifier_type and not is_generic_identifier_type:
                try:
                    close_pos = self.skip_qualified_type_suffix_tokens(type_pos + 1)
                    if token_value in self.declared_struct_names():
                        # `(S[2])0` zero-fills an array of the structure `S`.
                        close_pos = self.skip_type_array_suffix_tokens(close_pos)
                except SyntaxError:
                    return False
                star_pos = close_pos
                close_pos = self.skip_pointer_declarator_tokens(close_pos)
                if (
                    close_pos >= len(self.tokens)
                    or self.tokens[close_pos][0] != "RPAREN"
                ):
                    return False
                operand_pos = close_pos + 1
                if operand_pos >= len(self.tokens):
                    return False
                if self.tokens[operand_pos][0] in _SIGNS and names_a_value(
                    self.tokens, star_pos - 1
                ):
                    return False  # `(a.b) - c`, `(a)++`
                return self.is_cast_operand_start_token(
                    self.tokens[operand_pos][0],
                    names_type=close_pos > star_pos
                    or bool(_SIZED_SCALAR.fullmatch(token_value)),
                )
        elif token_type not in (
            self.DECLARATION_TYPE_TOKENS | self.RESOURCE_TYPE_TOKENS | {"VOID"}
        ):
            return False

        try:
            close_pos = self.skip_generic_type_suffix_tokens(type_pos + 1)
            # `(float[3])0` casts to an array type, the HLSL zero-fill idiom.
            # Only builtin type names take this path, so `(values[i])` is
            # still read as a parenthesized index expression.
            close_pos = self.skip_type_array_suffix_tokens(close_pos)
        except SyntaxError:
            return False
        close_pos = self.skip_pointer_declarator_tokens(close_pos)
        if close_pos >= len(self.tokens) or self.tokens[close_pos][0] != "RPAREN":
            return False

        operand_pos = close_pos + 1
        if operand_pos >= len(self.tokens):
            return False

        return self.is_cast_operand_start_token(
            self.tokens[operand_pos][0], names_type=True
        )

    def declared_struct_names(self):
        """The names every ``struct`` in the source declares."""
        if self._declared_struct_names is None:
            self._declared_struct_names = {
                following[1]
                for token, following in zip(self.tokens, self.tokens[1:])
                if token[0] == "STRUCT" and following[0] == "IDENTIFIER"
            }
        return self._declared_struct_names

    def is_cast_operand_start_token(self, token_type, names_type=False):
        """Whether a cast's operand can start with the token; ``names_type`` when a value cannot stand before it.

        ``(a) & b`` and ``(a) * b`` are binary operations unless ``a`` certainly names a type.
        """
        if names_type and token_type in {"BITWISE_AND", "MULTIPLY"}:
            return True
        return token_type in {
            "IDENTIFIER",
            "NUMBER",
            "LPAREN",
            "LBRACE",
            "INT",
            "FLOAT",
            "FVECTOR",
            "MATRIX",
            "UINT",
            "BOOL",
            "INCREMENT",
            "DECREMENT",
            "PLUS",
            "MINUS",
            "BITWISE_NOT",
            "NOT",
        }

    def parse_c_style_cast(self):
        self.eat("LPAREN")
        target_type = self.parse_type_name()
        if self.current_token[0] == "LBRACKET":
            target_type += self.parse_type_array_suffixes()
        target_type += self.parse_pointer_suffix()
        self.eat("RPAREN")
        return CastNode(target_type, self.parse_unary())

    def parse_primary(self):
        if (
            self.current_token[0] in self.CONTEXTUAL_IDENTIFIER_TOKENS
            or self.current_token[0] in self.EXPRESSION_TYPE_OPERAND_TOKENS
        ):
            if self.current_token[0] in self.EXPRESSION_TYPE_OPERAND_TOKENS:
                type_name = self.current_token[1]
                self.eat(self.current_token[0])
                if self.current_token[0] == "LESS_THAN":
                    type_name += self.parse_generic_type_suffix()
                if self.current_token[0] == "LBRACKET":
                    type_name += self.parse_type_array_suffixes()
                if self.current_token[0] == "IDENTIFIER":
                    var_name = self.current_token[1]
                    self.eat("IDENTIFIER")
                    if self.current_token[0] == "LBRAKET":
                        self.eat("LBRAKET")
                        if self.current_token[0] == "NUMBER":
                            index = self.current_token[1]
                        else:
                            index = self.current_token[1]
                            self.eat("IDENTIFIER")
                        self.eat("RBRAKET")
                        return VariableNode(type_name, f"{var_name}[{index}]")
                    return VariableNode(type_name, var_name)
                elif self.current_token[0] == "LPAREN":
                    return self.parse_postfix_suffixes(
                        self.parse_vector_constructor(type_name)
                    )
                elif self.current_token[0] == "LBRACE":
                    return self.parse_postfix_suffixes(
                        self.parse_vector_constructor(
                            type_name,
                            open_token="LBRACE",
                            close_token="RBRACE",
                        )
                    )
                elif self.current_token[0] == "DOT":
                    return self.parse_postfix_suffixes(VariableNode("", type_name))
                return self.parse_postfix_suffixes(VariableNode("", type_name))
            return self.parse_function_call_or_identifier()

        if self.current_token[0] == "LBRAKET":
            self.eat("LBRAKET")
            expr = self.parse_expression()
            self.eat("RBRAKET")
            return expr

        if self.current_token[0] == "LBRACKET":
            return self.parse_initializer_list("LBRACKET", "RBRACKET")

        if self.current_token[0] == "LBRACE":
            return self.parse_initializer_list()

        elif self.current_token[0] == "NUMBER":
            value = self.current_token[1]
            self.eat("NUMBER")
            return self.parse_postfix_suffixes(value)
        elif self.current_token[0] == "STRING":
            texts = []
            while self.current_token[0] == "STRING":
                texts.append(self.current_token[1])
                self.eat("STRING")
            return string_literal(texts)
        elif self.current_token[0] == "LPAREN":
            if self.is_lambda_expression_start():
                return self.parse_lambda_expression()
            self.eat("LPAREN")
            expr = self.parse_expression()
            if self.current_token[0] == "COMMA":
                expressions = [expr]
                while self.current_token[0] == "COMMA":
                    self.eat("COMMA")
                    expressions.append(self.parse_expression())
                self.eat("RPAREN")
                return self.parse_postfix_suffixes(ParenthesizedCommaNode(expressions))
            self.eat("RPAREN")
            return self.parse_postfix_suffixes(expr)
        else:
            raise SlangSyntaxError(
                f"Unexpected token in expression: {self.current_token[0]}"
            )

    def parse_initializer_list(self, open_token="LBRACE", close_token="RBRACE"):
        elements = []
        self.eat(open_token)
        while self.current_token[0] != close_token:
            if self.current_token[0] == "EOF":
                raise SlangSyntaxError("Unterminated initializer list")
            elements.append(self.parse_expression())
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
            elif self.current_token[0] != close_token:
                raise SlangSyntaxError(
                    f"Expected COMMA or {close_token} in initializer list, got {self.current_token[0]}"
                )
        self.eat(close_token)
        return InitializerListNode(elements)

    def parse_vector_constructor(
        self,
        type_name,
        open_token="LPAREN",
        close_token="RPAREN",
    ):
        self.eat(open_token)
        args = []
        while self.current_token[0] != close_token:
            args.append(self.parse_expression())
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
            elif self.current_token[0] != close_token:
                raise SlangSyntaxError(
                    f"Expected COMMA or {close_token}, got {self.current_token[0]}"
                )
        self.eat(close_token)
        return VectorConstructorNode(type_name, args)

    def is_lambda_expression_start(self):
        if self.current_token[0] != "LPAREN":
            return False

        depth = 0
        index = self.pos
        while index < len(self.tokens):
            token_type = self.tokens[index][0]
            if token_type == "LPAREN":
                depth += 1
            elif token_type == "RPAREN":
                depth -= 1
                if depth == 0:
                    next_index = index + 1
                    return (
                        next_index < len(self.tokens)
                        and self.tokens[next_index][0] == "FAT_ARROW"
                    )
            elif token_type == "EOF":
                return False
            index += 1

        return False

    def parse_lambda_expression(self):
        self.eat("LPAREN")
        args = []
        while self.current_token[0] != "RPAREN":
            args.append(self.parse_lambda_parameter())
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
            elif self.current_token[0] != "RPAREN":
                raise SlangSyntaxError(
                    f"Expected COMMA or RPAREN in lambda parameters, got {self.current_token[0]}"
                )
        self.eat("RPAREN")
        self.eat("FAT_ARROW")

        if self.current_token[0] == "LBRACE":
            args.append(self.parse_lambda_block_body())
        else:
            args.append(self.parse_expression())
        return FunctionCallNode("lambda", args)

    def parse_lambda_parameter(self):
        tokens = []
        angle_depth = 0
        paren_depth = 0
        bracket_depth = 0

        while self.current_token[0] != "EOF":
            token_type = self.current_token[0]
            if (
                token_type in {"COMMA", "RPAREN"}
                and angle_depth == 0
                and paren_depth == 0
                and bracket_depth == 0
            ):
                break

            if token_type == "LESS_THAN":
                angle_depth += 1
            elif token_type == "GREATER_THAN" and angle_depth > 0:
                angle_depth -= 1
            elif token_type == "LPAREN":
                paren_depth += 1
            elif token_type == "RPAREN" and paren_depth > 0:
                paren_depth -= 1
            elif token_type == "LBRACKET":
                bracket_depth += 1
            elif token_type == "RBRACKET" and bracket_depth > 0:
                bracket_depth -= 1

            tokens.append(self.current_token)
            self.eat(token_type)

        raw = self.format_lambda_raw_tokens(tokens).strip()
        if not raw:
            raise SlangSyntaxError("Expected lambda parameter")

        parts = raw.rsplit(None, 1)
        if len(parts) == 1:
            return VariableNode("", raw)
        return VariableNode(parts[0], parts[1])

    def parse_lambda_block_body(self):
        tokens = []
        depth = 0
        while self.current_token[0] != "EOF":
            token = self.current_token
            token_type = token[0]
            tokens.append(token)
            self.eat(token_type)
            if token_type == "LBRACE":
                depth += 1
            elif token_type == "RBRACE":
                depth -= 1
                if depth == 0:
                    return self.format_lambda_raw_tokens(tokens)

        raise SlangSyntaxError("Unterminated lambda block body")

    def format_lambda_raw_tokens(self, tokens):
        text = ""
        previous = None
        for token_type, value in tokens:
            value = str(value)
            if not text:
                text = "{ " if value == "{" else value
            elif value in {")", "]", ";", ",", ":"}:
                text = text.rstrip() + value
                if value in {";", ","}:
                    text += " "
            elif value == "}":
                if not text.endswith((" ", "{")):
                    text += " "
                text += value
            elif value in {"(", "[", "."}:
                text = text.rstrip() + value
            elif value == "{":
                if not text.endswith(" "):
                    text += " "
                text += value + " "
            elif previous and previous[1] in {"(", "[", "."}:
                text += value
            elif text.endswith((" ", "{")):
                text += value
            else:
                text += " " + value
            previous = (token_type, value)
        return text.strip()

    def parse_function_call_or_identifier(self):
        name = self.parse_contextual_identifier()
        while True:
            if (
                self.current_token[0] == "LESS_THAN"
                and self.is_generic_expression_suffix()
            ):
                name += self.parse_generic_type_suffix()
                continue
            if (
                self.current_token[0] == "COLON"
                and self.pos + 1 < len(self.tokens)
                and self.tokens[self.pos + 1][0] == "COLON"
                and self.pos + 2 < len(self.tokens)
                and self.tokens[self.pos + 2][0] == "IDENTIFIER"
            ):
                self.eat("COLON")
                self.eat("COLON")
                name += f"::{self.current_token[1]}"
                self.eat("IDENTIFIER")
                continue
            break
        if self.current_token[0] == "LBRACKET" and self.is_array_constructor_suffix():
            name += self.parse_type_array_suffixes()
            return self.parse_postfix_suffixes(self.parse_vector_constructor(name))
        if name == "__intrinsic_asm" and self.current_token[0] == "STRING":
            arg = self.current_token[1]
            self.eat("STRING")
            node = FunctionCallNode(name, [arg])
            return self.parse_postfix_suffixes(node)
        if self.current_token[0] == "LPAREN":
            node = self.parse_function_call(name)
        else:
            node = VariableNode("", name)
        return self.parse_postfix_suffixes(node)

    def is_array_constructor_suffix(self):
        index = self.pos
        depth = 0
        while index < len(self.tokens):
            token_type = self.tokens[index][0]
            if token_type == "LBRACKET":
                depth += 1
            elif token_type == "RBRACKET":
                depth -= 1
                if depth == 0:
                    return (
                        index + 1 < len(self.tokens)
                        and self.tokens[index + 1][0] == "LPAREN"
                    )
            elif token_type == "EOF":
                return False
            index += 1
        return False

    def is_generic_expression_suffix(self):
        try:
            suffix_end = self.skip_generic_type_suffix_tokens(self.pos)
        except SyntaxError:
            return False
        if suffix_end >= len(self.tokens):
            return False
        if self.generic_expression_suffix_crosses_boundary(suffix_end):
            return False
        if any(token[0] == "COMMA" for token in self.tokens[self.pos : suffix_end]):
            if names_a_value(self.tokens, self.pos - 1):
                return False  # ``f(a < b, c > (d))``
        if self.tokens[suffix_end][0] == "COLON":
            return (
                suffix_end + 1 < len(self.tokens)
                and self.tokens[suffix_end + 1][0] == "COLON"
            )
        return self.tokens[suffix_end][0] in {
            "COMMA",
            "DOT",
            "LPAREN",
            "RPAREN",
            "SEMICOLON",
        }

    def generic_expression_suffix_crosses_boundary(self, suffix_end):
        # The operators stand between two comparisons, ``a < b && c > (d)``.
        boundary_tokens = frozenset(
            """SEMICOLON LBRACE RBRACE LPAREN RPAREN AND OR QUESTION EQUAL NOT_EQUAL LESS_EQUAL GREATER_EQUAL EQUALS
            BITWISE_AND BITWISE_OR BITWISE_XOR""".split()
        )
        for index in range(self.pos + 1, suffix_end - 1):
            if self.tokens[index][0] in boundary_tokens:
                return True
        return False

    def parse_call_arguments(self):
        self.eat("LPAREN")
        args = []
        while self.current_token[0] != "RPAREN":
            args.append(self.parse_expression())
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
            elif self.current_token[0] != "RPAREN":
                raise SlangSyntaxError(
                    f"Expected COMMA or RPAREN, got {self.current_token[0]}"
                )
        self.eat("RPAREN")
        return args

    def parse_call(self, callee):
        args = self.parse_call_arguments()
        if isinstance(callee, VariableNode):
            return FunctionCallNode(callee.name, args)
        if isinstance(callee, MemberAccessNode):
            return MethodCallNode(callee.object, callee.member, args)
        return CallNode(callee, args)

    def parse_postfix_suffixes(self, node):
        while True:
            if self.current_token[0] == "LPAREN":
                node = self.parse_call(node)
                continue

            if self.current_token[0] == "DOT":
                self.eat("DOT")
                if self.current_token[0] != "IDENTIFIER":
                    raise SlangSyntaxError(
                        f"Expected identifier after dot, got {self.current_token[0]}"
                    )
                member = self.current_token[1]
                self.eat("IDENTIFIER")
                if (
                    self.current_token[0] == "LESS_THAN"
                    and self.is_generic_expression_suffix()
                ):
                    member += self.parse_generic_type_suffix()
                node = MemberAccessNode(node, member)
                continue

            if self.is_pointer_member_access_operator():
                self.eat("MINUS")
                self.eat("GREATER_THAN")
                if self.current_token[0] != "IDENTIFIER":
                    raise SlangSyntaxError(
                        "Expected identifier after pointer member access, "
                        f"got {self.current_token[0]}"
                    )
                member = self.current_token[1]
                self.eat("IDENTIFIER")
                if (
                    self.current_token[0] == "LESS_THAN"
                    and self.is_generic_expression_suffix()
                ):
                    member += self.parse_generic_type_suffix()
                node = MemberAccessNode(node, member)
                continue

            if self.current_token[0] == "LBRACKET":
                self.eat("LBRACKET")
                index = self.parse_subscript_index()
                self.eat("RBRACKET")
                node = ArrayAccessNode(node, index)
                continue

            if self.current_token[0] == "INCREMENT":
                self.eat("INCREMENT")
                return UnaryOpNode("POST_INCREMENT", self.valid_postfix_update(node))

            if self.current_token[0] == "DECREMENT":
                self.eat("DECREMENT")
                return UnaryOpNode("POST_DECREMENT", self.valid_postfix_update(node))

            return node

    def is_pointer_member_access_operator(self):
        return (
            self.current_token[0] == "MINUS"
            and self.pos + 1 < len(self.tokens)
            and self.tokens[self.pos + 1][0] == "GREATER_THAN"
        )

    def parse_subscript_index(self):
        if self.current_token[0] == "RBRACKET":
            return None

        indices = [self.parse_expression()]
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            indices.append(self.parse_expression())

        if len(indices) == 1:
            return indices[0]
        return ParenthesizedCommaNode(indices)

    def valid_postfix_update(self, node):
        if isinstance(node, (VariableNode, MemberAccessNode, ArrayAccessNode)):
            return node
        raise SlangSyntaxError(f"Invalid postfix update target: {type(node).__name__}")

    def parse_function_call(self, name):
        arguments = self.parse_call_arguments()
        if name == "printf":
            arguments = print_arguments(arguments)
        return FunctionCallNode(name, arguments)

    def parse_member_access(self, object):
        self.eat("DOT")
        if self.current_token[0] != "IDENTIFIER":
            raise SlangSyntaxError(
                f"Expected identifier after dot, got {self.current_token[0]}"
            )
        member = self.current_token[1]
        self.eat("IDENTIFIER")

        if self.current_token[0] == "DOT":
            return self.parse_member_access(MemberAccessNode(object, member))

        return MemberAccessNode(object, member)
