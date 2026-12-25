"""Slang AST Node definitions"""

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CallNode,
    CaseNode,
    CastNode,
    ContinueNode,
    DiscardNode,
    DoWhileNode,
    EnumNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    ShaderNode,
    StructNode,
    SwitchNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
    WhileNode,
)

# Keep common AST imports used for re-exports (autoflake-safe).
_COMMON_NODES = (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CallNode,
    CastNode,
    CaseNode,
    ContinueNode,
    DiscardNode,
    DoWhileNode,
    EnumNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    ShaderNode,
    StructNode,
    SwitchNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
    WhileNode,
)

# Slang-specific nodes


class ImportNode(ASTNode):
    """Node representing an import statement"""

    def __init__(self, module_path, imported_items=None, alias=None):
        self.module_path = module_path
        self.module_name = module_path
        self.imported_items = imported_items or []
        self.alias = alias

    def __repr__(self):
        return f"ImportNode(module_path={self.module_path}, imported_items={self.imported_items}, alias={self.alias})"


class ExportNode(ASTNode):
    """Node representing an export statement"""

    def __init__(self, exported_items):
        self.exported_items = exported_items
        self.item = exported_items

    def __repr__(self):
        return f"ExportNode(exported_items={self.exported_items})"


class TypedefNode(ASTNode):
    """Node representing a type alias"""

    def __init__(self, name, target_type):
        self.name = name
        self.target_type = target_type
        self.original_type = name
        self.new_type = target_type

    def __repr__(self):
        return f"TypedefNode(name={self.name}, target_type={self.target_type})"


class GenericNode(ASTNode):
    """Node representing a generic type parameter"""

    def __init__(self, name, constraints=None):
        self.name = name
        self.constraints = constraints or []

    def __repr__(self):
        return f"GenericNode(name={self.name}, constraints={self.constraints})"


class GenericConstraintNode(ASTNode):
    """Node representing a simple generic conformance constraint."""

    def __init__(self, parameter, constraint_type):
        self.parameter = parameter
        self.constraint_type = constraint_type

    def __repr__(self):
        return (
            "GenericConstraintNode("
            f"parameter={self.parameter}, constraint_type={self.constraint_type})"
        )


class ParenthesizedCommaNode(ASTNode):
    """Node representing a parenthesized comma expression."""

    def __init__(self, expressions):
        self.expressions = expressions

    def __repr__(self):
        return f"ParenthesizedCommaNode(expressions={self.expressions})"


class DeferNode(ASTNode):
    """Node representing a Slang defer statement."""

    def __init__(self, body):
        self.body = body

    def __repr__(self):
        return f"DeferNode(body={self.body})"


class PackNode(ASTNode):
    """Node representing ``expand expression`` or ``each expression``, by its ``kind``."""

    def __init__(self, kind, expression):
        self.kind = kind
        self.expression = expression

    def __repr__(self):
        return f"PackNode(kind={self.kind}, expression={self.expression})"


class ThrowNode(ASTNode):
    """Node representing ``throw error;``."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"ThrowNode(value={self.value})"


class TryNode(ASTNode):
    """Node representing ``try call(...)``, a call of a function that can throw."""

    def __init__(self, call):
        self.call = call

    def __repr__(self):
        return f"TryNode(call={self.call})"


class CatchNode(ASTNode):
    """Node representing one ``catch`` of a :class:`DoCatchNode`; without a type it takes every error."""

    def __init__(self, error_type, name, body):
        self.error_type = error_type
        self.name = name
        self.body = body

    def __repr__(self):
        return f"CatchNode(error_type={self.error_type}, name={self.name}, body={self.body})"


class DoCatchNode(ASTNode):
    """Node representing ``do { ... } catch (E e) { ... }``."""

    def __init__(self, body, handlers):
        self.body = body
        self.handlers = handlers

    def __repr__(self):
        return f"DoCatchNode(body={self.body}, handlers={self.handlers})"


class AssociatedTypeNode(ASTNode):
    """Node representing a Slang interface associated type requirement."""

    def __init__(self, name, constraint_type=None, target_type=None, qualifiers=None):
        self.name = name
        self.constraint_type = constraint_type
        self.target_type = target_type
        self.qualifiers = qualifiers or []

    def __repr__(self):
        return (
            "AssociatedTypeNode("
            f"name={self.name}, constraint_type={self.constraint_type}, "
            f"target_type={self.target_type})"
        )


class InterfaceNode(ASTNode):
    """Node representing a Slang interface declaration."""

    def __init__(
        self,
        name,
        methods=None,
        generic_parameters=None,
        associated_types=None,
        properties=None,
        value_requirements=None,
    ):
        self.name = name
        self.methods = methods or []
        self.generic_parameters = generic_parameters
        self.associated_types = associated_types or []
        self.properties = properties or []
        self.value_requirements = value_requirements or []

    def __repr__(self):
        return f"InterfaceNode(name={self.name}, methods={len(self.methods)})"


class ExtensionNode(ASTNode):
    """Node representing a Slang extension"""

    def __init__(self, extended_type, methods, conformances=None):
        self.extended_type = extended_type
        self.methods = methods
        self.conformances = conformances or []

    def __repr__(self):
        return (
            "ExtensionNode("
            f"extended_type={self.extended_type}, conformances={self.conformances}, "
            f"methods={len(self.methods)})"
        )
