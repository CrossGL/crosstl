"""Member functions defined in CUDA struct and class bodies.

A struct body can define member functions next to its data members. The parser keeps each one whose receiver
CrossGL can pass as an ordinary parameter: a named, non-static, non-virtual, non-template member function with a
body. It stores them on the struct node as ``methods``, and :mod:`crosstl.backend.CUDA.struct_methods` turns each
into a free function that takes the receiver first. Constructors, with their member initializers, go into
``constructors`` and ``friend`` functions defined in the body into ``friends``, both for
:mod:`crosstl.backend.CUDA.record_operators`. Every other member function, such as a conversion function, a template,
a member of a struct template or a declaration defined outside the class, is skipped as before. The name of every member function, kept or skipped, goes into ``struct_method_names`` on the program, so
that a member call the importer cannot resolve to a kept function is refused instead of written through as a member
call that no target declares.
"""

from crosstl.translator.refusals import CudaSyntaxError

from ..CudaAst import FunctionNode, InitializerListNode, KernelNode

__all__ = ["CudaStructMethodMixin"]


class _StructMethodSink:
    """The member functions kept for one struct body while it is parsed."""

    def __init__(self, owner, keep):
        self.owner = owner
        self.keep = keep
        self.methods = []
        self.constructors = []
        self.conversions = []
        self.friends = []
        self.static_methods = []
        self.member_types = []
        self.method_templates = []


class CudaStructMethodMixin:
    """Struct member-function members of ``CudaParser``."""

    STRUCT_METHOD_REJECTED_IDENTIFIERS = frozenset({"friend", "explicit", "virtual"})
    STRUCT_METHOD_POST_QUALIFIERS = frozenset({"noexcept"})

    @property
    def struct_method_sinks(self):
        sinks = self.__dict__.get("_struct_method_sinks")
        if sinks is None:
            sinks = self.__dict__["_struct_method_sinks"] = []
        return sinks

    @property
    def struct_method_names(self):
        names = self.__dict__.get("_struct_method_names")
        if names is None:
            names = self.__dict__["_struct_method_names"] = set()
        return names

    def begin_struct_methods(self, owner, start_index, is_template=False):
        """Start keeping the member functions of the struct named ``owner`` declared at ``start_index``.

        A structure with template arguments in its name, or after a ``template`` parameter list, keeps them only
        when ``is_template`` says that its parameters are known, so that it can be instantiated.
        """
        previous = self.tokens[start_index - 1][0] if start_index > 0 else None
        keep = is_template or (
            "<" not in str(owner) and previous not in {"GREATER_THAN", "SHIFT_RIGHT"}
        )
        self.struct_method_sinks.append(_StructMethodSink(owner, keep))

    def end_struct_methods(self, node):
        """Attach the member functions kept since :meth:`begin_struct_methods` to ``node``."""
        sink = self.struct_method_sinks.pop()
        node.methods = list(sink.methods)
        node.constructors = list(sink.constructors)
        node.constructors_kept = sink.keep
        node.conversions = list(sink.conversions)
        node.friends = list(sink.friends)
        node.static_methods = list(sink.static_methods)
        node.member_types = list(sink.member_types)
        node.method_templates = list(sink.method_templates)
        return node

    def parse_friend_function(self):
        """Keep a ``friend`` function that the current struct body defines; skip a declaration or a template."""
        start = self.current_index
        sink = self.struct_method_sinks[-1] if self.struct_method_sinks else None
        if sink is not None and sink.keep:
            self.eat("IDENTIFIER")
            try:
                function = self.parse_function()
            except CudaSyntaxError:
                function = None
            if isinstance(function, FunctionNode) and function.body is not None:
                if not isinstance(function, KernelNode):
                    sink.friends.append(function)
                    return
            self.move_to_token(start)
        self.skip_struct_method()

    def move_to_token(self, index):
        self.current_index = index
        self.current_token = self.tokens[index]

    def parse_struct_constructor(self, sink):
        """Keep the constructor at the current token on ``sink``; return whether there is one it can read."""
        start = self.current_index
        qualifiers = []
        while (
            self.current_token[0] in self.FUNCTION_SPECIFIER_TOKENS
            or self.is_function_identifier_specifier()
            or self.current_token[1] == "explicit"
        ):
            if self.current_token[0] in self.FUNCTION_ATTRIBUTE_TOKENS:
                self.parse_function_attribute()
            else:
                qualifiers.append(self.current_token[1])
                self.eat(self.current_token[0])
        owner = str(sink.owner).partition("<")[0]
        if (
            self.current_token != ("IDENTIFIER", owner)
            or self.current_index + 1 >= len(self.tokens)
            or self.tokens[self.current_index + 1][0] != "LPAREN"
        ):
            self.move_to_token(start)
            return False
        self.eat("IDENTIFIER")
        source_name = self.constructor_name(owner)
        try:
            params = self.parse_parameters()
            self.skip_post_function_qualifiers()
            initializers = self.parse_in_function(
                source_name, self.parse_member_initializers
            )
        except CudaSyntaxError:
            self.move_to_token(start)
            return False
        body = None
        if self.current_token[0] == "LBRACE":
            body = self.parse_in_function(source_name, self.parse_block)
        elif self.current_token[0] == "ASSIGN":
            defaulted = self.tokens[self.current_index + 1][1] == "default"
            self.skip_function_declaration_assignment_suffix()
            body = [] if defaulted else None
        elif self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        function = FunctionNode(owner, owner, params, body, qualifiers, [])
        function.member_initializers = initializers
        function.struct_method_owner = owner
        sink.constructors.append(function)
        return True

    def parse_conversion_function(self, sink):
        """Keep the conversion function at the current token, ``operator float() const``; return whether there is one."""
        start = self.current_index
        qualifiers = []
        while (
            self.current_token[0] in self.FUNCTION_SPECIFIER_TOKENS
            or self.is_function_identifier_specifier()
            or self.current_token[1] == "explicit"
        ):
            if self.current_token[0] in self.FUNCTION_ATTRIBUTE_TOKENS:
                self.parse_function_attribute()
            else:
                qualifiers.append(self.current_token[1])
                self.eat(self.current_token[0])
        if self.current_token[1] == "operator" and (
            self.operator_function_name_end_index_at(self.current_index) is None
        ):
            try:
                self.eat(self.current_token[0])
                target = self.parse_type()
                self.eat("LPAREN")
                self.eat("RPAREN")
                is_const = self.current_token[0] == "CONST"
                self.skip_post_function_qualifiers()
                body = self.parse_in_function(f"operator {target}", self.parse_block)
            except CudaSyntaxError:
                self.move_to_token(start)
                return False
            name = f"operator {target}"
            function = FunctionNode(target, name, [], body, qualifiers, [])
            function.struct_method_owner = str(sink.owner)
            function.struct_method_is_const = is_const
            sink.conversions.append(function)
            return True
        self.move_to_token(start)
        return False

    def parse_member_initializers(self):
        """``: a(x), b{y}`` as ``[("a", [x]), ("b", [y])]``."""
        initializers = []
        if self.current_token[0] != "COLON":
            return initializers
        self.eat("COLON")
        while True:
            name = self.eat("IDENTIFIER")[1]
            if self.current_token[0] == "LBRACE":
                values = self.parse_initializer_list()
                arguments = (
                    values.elements
                    if len(values.elements) < 2
                    else [InitializerListNode(values.elements)]
                )
            else:
                arguments = self.parse_argument_list()
            initializers.append((name, arguments))
            if self.current_token[0] != "COMMA":
                return initializers
            self.eat("COMMA")

    def parse_or_skip_struct_method(self):
        """Keep the member function at the current token when it can be lowered; otherwise skip it."""
        sink = self.struct_method_sinks[-1] if self.struct_method_sinks else None
        owner = sink.owner if sink is not None else None
        if sink is not None and (
            self.parse_struct_constructor(sink) or self.parse_conversion_function(sink)
        ):
            return
        if sink is not None and self.parse_method_template(sink):
            return
        name, plain, is_const = self.struct_method_signature_at(
            self.current_index, owner
        )
        is_static = False
        if name is not None:
            self.struct_method_names.add(name)
            if not plain:
                _name, is_static, _const = self.struct_method_signature_at(
                    self.current_index, owner, allow_static=True
                )
        if sink is not None and sink.keep and (plain or is_static):
            known_functions = set(self.user_function_names)
            self.move_to_token(
                self.skip_cpp_attribute_specifiers_at_index(self.current_index)
            )
            function = self.parse_function()
            # A member function's name is not a free function name of the program.
            self.user_function_names = known_functions
            if (
                isinstance(function, FunctionNode)
                and not isinstance(function, KernelNode)
                and function.body is not None
            ):
                function.struct_method_owner = owner
                function.struct_method_is_const = is_const
                if is_static:
                    function.qualifiers = list(
                        dict.fromkeys([*(function.qualifiers or []), "static"])
                    )
                    sink.static_methods.append(function)
                else:
                    sink.methods.append(function)
            return
        self.skip_struct_method()

    def parse_method_template(self, sink):
        """Keep the member template at the current token for :mod:`..member_templates`; return whether there is one."""
        if self.current_token[0] != "TEMPLATE" or not sink.keep:
            return False
        name, _plain, is_const = self.struct_method_signature_at(
            self.current_index, sink.owner
        )
        if name is None:
            return False
        start, known_functions = self.current_index, set(self.user_function_names)
        try:
            self.parse_template_declaration()
            function = self.parse_function()
        except CudaSyntaxError:
            function = None
        self.user_function_names = known_functions
        if (
            not isinstance(function, FunctionNode)
            or isinstance(function, KernelNode)
            or not function.template_parameters
            or function.body is None
        ):
            self.move_to_token(start)
            return False
        self.struct_method_names.add(name)
        function.struct_method_owner = str(sink.owner)
        function.struct_method_is_const = is_const
        sink.method_templates.append(function)
        return True

    def struct_method_signature_at(self, index, owner, allow_static=False):
        """``(name, plain, is_const)`` of the member function that starts at ``index``.

        ``name`` is ``None`` for a constructor, destructor or conversion function, which no member call names, and
        ``operator+`` for an operator. ``plain`` says whether the parser keeps the function (see the module docstring), and ``is_const``
        whether it is declared ``const``.
        """
        tokens = self.tokens
        plain = True
        if index < len(tokens) and tokens[index][0] == "TEMPLATE":
            plain = False
            index = self.skip_optional_template_declaration_at_index(index)
        prefix_start = index
        while True:
            start = index
            index = self.skip_cpp_attribute_specifiers_at_index(index)
            index = self.skip_struct_method_specifiers_at_index(index)
            if index == start:
                break
        for token_type, token_value in tokens[prefix_start:index]:
            if allow_static and token_type == "STATIC":
                continue
            if token_type in {"STATIC", "VIRTUAL"} or (
                token_type == "IDENTIFIER"
                and token_value in self.STRUCT_METHOD_REJECTED_IDENTIFIERS
            ):
                plain = False
        if index >= len(tokens):
            return None, False, False
        token_type, token_value = tokens[index]
        if token_value == "operator" or token_type == "BITWISE_NOT":
            return None, False, False
        if token_type == "IDENTIFIER" and index + 1 < len(tokens):
            if tokens[index + 1][0] == "LPAREN" and token_value == owner:
                return None, False, False
        name_index = self.skip_type_at_index(
            index, allow_unknown_identifier_declarator=True
        )
        if name_index is None or name_index >= len(tokens):
            return None, False, False
        name_index = self.skip_return_pointer_suffix_at_index(name_index)
        while name_index < len(tokens) and (
            tokens[name_index][0] in self.POST_RETURN_FUNCTION_SPECIFIER_TOKENS
            or self.is_function_identifier_specifier_at_index(name_index)
        ):
            name_index += 1
        if name_index + 1 >= len(tokens):
            return None, False, False
        if not self.is_function_name_token(tokens[name_index]):
            return None, False, False
        name = tokens[name_index][1]
        if name == "operator":
            end = self.operator_function_name_end_index_at(name_index)
            if end is None or end >= len(tokens):
                return None, False, False
            name += "".join(value for _type, value in tokens[name_index + 1 : end])
            name_index = end - 1
        if tokens[name_index + 1][0] != "LPAREN":
            return name, False, False
        index = self.skip_balanced_tokens_at_index(name_index + 1, "LPAREN", "RPAREN")
        if index is None:
            return name, False, False
        is_const = False
        while index < len(tokens):
            token_type, token_value = tokens[index]
            if token_type == "CONST":
                is_const = True
                index += 1
                continue
            if (
                token_type == "IDENTIFIER"
                and token_value in self.STRUCT_METHOD_POST_QUALIFIERS
            ):
                index += 1
                if index < len(tokens) and tokens[index][0] == "LPAREN":
                    plain = False
                continue
            break
        # A body or a plain declaration; ``volatile``, ref-qualifiers, ``override``, ``final``, ``= default``,
        # ``= delete``, ``= 0`` and trailing return types are not kept.
        if index >= len(tokens) or tokens[index][0] not in {"LBRACE", "SEMICOLON"}:
            plain = False
        return name, plain, is_const
