"""Slang output: a pointer into one storage buffer becomes an element offset into it.

CrossGL, like C, forms pointers into a storage buffer declared ``buffer T* data`` and keeps them in locals and
helper parameters: ``float* p = &data[i]``, ``float* q = p - i``, ``q = q + 1``, then reads and writes through them
with ``*p``, ``q[k]``, ``*(q + k)`` and ``p->member``. The Slang generator declares the buffer as
``RWStructuredBuffer<T>``, which has no address a ``T*`` could hold (Slang User's Guide, "Pointers (limited)"), so
:mod:`.slang_pointer_declarations` refused every such pointer.

A pointer that only ever points into one buffer is that buffer and an element offset, and every access through it
reads or writes the buffer at an offset, so :func:`lower_slang_buffer_pointer_offsets` keeps the offset instead:
the pointer becomes an ``int``, each definition of it computes the offset it points at, and each access through it
indexes the buffer.

.. code-block:: c

    float* p = &data[i];        int p = int(i);
    *p = 2.0;                   data[uint(p)] = 2.0;
    float* q = p + 1;           int q = p + 1;
    q[k] += *(q - 1);           data[uint(q + int(k))] += data[uint(q - 1)];
    q = q + 1;                  q = q + 1;
    bool same = p == q;         bool same = p == q;

A helper's pointer parameter is lowered the same way when every call passes it a pointer into one buffer declared
at program or stage scope, which the helper then indexes by name; the call passes the offset.

A pointer is lowered when its element type is the buffer's, every definition of it is a pointer into that buffer
(the buffer, ``&data[e]``, ``&*r``, another such pointer, ``+`` or ``-`` of an integer, or a conditional of two of
them), and every use of it accesses an element, defines another such pointer, is passed to such a parameter, steps
with ``++``, ``--``, ``+=`` or ``-=``, or is compared with or subtracted from a pointer into the same buffer. Any
other pointer, such as one that is returned, passed to a built-in, converted, tested as a condition or that points
into two buffers, has no such form. A program with one is left as it was, for :mod:`.slang_pointer_declarations` to
refuse each of its pointers.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .generic_pointer_deduction import STRUCTURED_BUFFER_TYPE_NAMES
from .generic_pointer_spaces import function_body_nodes, program_function_nodes
from .stage_utils import STAGE_QUALIFIER_NAMES, function_stage_name

__all__ = ["lower_slang_buffer_pointer_offsets"]

_STEPS = frozenset({"+", "-"})
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})
_INCREMENTS = frozenset({"++", "--"})
# The buffer of a pointer whose definitions have not been seen yet, and of one that cannot be lowered.
_UNKNOWN = object()
_CONFLICT = object()


def _is_buffer(declaration):
    qualifiers = getattr(declaration, "qualifiers", None) or []
    return "buffer" in {str(q).lower() for q in qualifiers}


def _pointer_type(declaration, type_field):
    declared = getattr(declaration, type_field, None)
    if isinstance(declared, A.PointerType) and not _is_buffer(declaration):
        return declared
    return None


def _same_type(left, right):
    return repr(left) == repr(right)


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    if isinstance(stages, A.StageMap):
        return [s for key in stages.keys() for s in stages.all_for_stage(key)]
    if isinstance(stages, dict):
        return list(stages.values())
    return list(stages)


def _buffer_element(declaration, type_field, pointers_bind_buffers=False):
    """The element type of the storage buffer ``declaration`` declares, or ``None``.

    That is ``buffer T* name``, a structured buffer such as ``RWStructuredBuffer<T> name`` (the import of Slang
    and HLSL), or, with ``pointers_bind_buffers``, any ``T* name``.
    """
    declared = getattr(declaration, type_field, None)
    if isinstance(declared, A.PointerType):
        if pointers_bind_buffers or _is_buffer(declaration):
            return declared.pointee_type
        return None
    arguments = getattr(declared, "generic_args", None) or []
    if (
        isinstance(declared, A.NamedType)
        and declared.name in STRUCTURED_BUFFER_TYPE_NAMES
        and len(arguments) == 1
        and isinstance(arguments[0], A.TypeNode)
    ):
        return arguments[0]
    return None


def _module_buffers(program):
    """``{name: element type}`` of the storage buffers declared at program and stage scope."""
    declarations = list(getattr(program, "global_variables", None) or [])
    for stage in _stages(program):
        declarations.extend(getattr(stage, "local_variables", None) or [])
    buffers, clashing = {}, set()
    for declaration in declarations:
        element = _buffer_element(declaration, "var_type")
        if element is None:
            continue
        known = buffers.setdefault(declaration.name, element)
        if not _same_type(known, element):
            clashing.add(declaration.name)
    return {name: t for name, t in buffers.items() if name not in clashing}


def _is_entry(program, function):
    if function_stage_name(function) in STAGE_QUALIFIER_NAMES:
        return True
    return any(getattr(s, "entry_point", None) is function for s in _stages(program))


def _replace(parent, old, new):
    """Put ``new`` where ``parent`` holds ``old``, under every field name that aliases it."""
    for field, value in list(vars(parent).items()):
        if field in A.AST_CHILD_FIELD_EXCLUSIONS:
            continue
        if value is old:
            setattr(parent, field, new)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if item is old:
                    value[index] = new


def _int(expression):
    literal_type = getattr(expression, "literal_type", None)
    if (
        isinstance(expression, A.LiteralNode)
        and isinstance(expression.value, int)
        and getattr(literal_type, "name", None) == "int"
    ):
        return expression
    return A.FunctionCallNode(A.IdentifierNode("int"), [expression])


def _sum(terms):
    """``terms``, ``(sign, int expression)`` pairs in order, as one ``int`` expression (``0`` for none)."""
    result = None
    for sign, term in terms:
        if isinstance(term, A.LiteralNode) and term.value == 0 and len(terms) > 1:
            continue
        if result is None:
            result = term if sign == "+" else A.UnaryOpNode("-", term)
        else:
            result = A.BinaryOpNode(result, sign, term)
    return A.LiteralNode(0, A.PrimitiveType("int")) if result is None else result


def _element(buffer, offset):
    index = A.FunctionCallNode(A.IdentifierNode("uint"), [offset])
    return A.ArrayAccessNode(A.IdentifierNode(buffer), index)


def _merge(current, base):
    if base is None or current is _CONFLICT or base is _CONFLICT:
        return _CONFLICT
    if base is _UNKNOWN:
        return current
    if current is _UNKNOWN:
        return base
    return current if current == base else _CONFLICT


class _Function:
    """One function: its pointer locals and parameters, the buffers it names, and its parent links."""

    def __init__(self, program, function, buffers):
        self.function = function
        entry = _is_entry(program, function)
        self.parameters = [] if entry else list(function.parameters or [])
        declared = {}
        for parameter in self.parameters:
            declared.setdefault(parameter.name, []).append(
                _pointer_type(parameter, "param_type")
            )
        self.declarations = [
            node
            for node in function_body_nodes(function)
            if isinstance(node, A.VariableNode)
        ]
        for node in self.declarations:
            declared.setdefault(node.name, []).append(_pointer_type(node, "var_type"))
        # The pointer parameters of an entry point, and the buffer parameters of a helper, bind buffers.
        local_buffers = {}
        for parameter in function.parameters or []:
            element = _buffer_element(parameter, "param_type", entry)
            if element is not None:
                local_buffers[parameter.name] = element
        # Pointer name -> element type, for the names that every declaration declares a pointer to one type.
        self.pointers = {}
        for name, types in declared.items():
            if name in local_buffers or None in types:
                continue
            if all(_same_type(t.pointee_type, types[0].pointee_type) for t in types):
                self.pointers[name] = types[0].pointee_type
        self.parameter_index = {
            p.name: i for i, p in enumerate(self.parameters) if p.name in self.pointers
        }
        hidden = set(declared) | set(local_buffers)
        # Buffer name -> (element type, whether a helper the function calls names the same buffer).
        self.buffers = {n: (t, True) for n, t in buffers.items() if n not in hidden}
        self.buffers.update((n, (t, False)) for n, t in local_buffers.items())
        self.parents, self.depths = {}, {id(function.body): 0}
        for node in [function.body, *function_body_nodes(function)]:
            if not isinstance(node, A.ASTNode):
                continue
            for child in node.child_nodes():
                if id(child) not in self.parents:
                    self.parents[id(child)] = node
                    self.depths[id(child)] = self.depths.get(id(node), 0) + 1

    def pointer_names(self, node):
        if not isinstance(node, A.ASTNode):
            return set()
        return {
            n.name
            for n in node.walk()
            if isinstance(n, A.IdentifierNode) and n.name in self.pointers
        }


class _Lowering:
    def __init__(self, program):
        buffers = _module_buffers(program)
        self.functions = [
            _Function(program, function, buffers)
            for function in program_function_nodes(program)
            if isinstance(getattr(function, "body", None), A.BlockNode)
        ]
        self.by_name = {}
        for info in self.functions:
            self.by_name.setdefault(info.function.name, []).append(info)
        self.bases = {
            (id(info), name): _UNKNOWN
            for info in self.functions
            for name in info.pointers
        }
        for infos in self.by_name.values():
            if len(infos) > 1:
                # A call names an overload only through its argument types; pass no offsets to any of them.
                for info in infos:
                    for name in info.parameter_index:
                        self.bases[(id(info), name)] = _CONFLICT

    # Pointer expressions ---------------------------------------------------------------------------------------

    def base(self, info, node):
        """The buffer ``node`` points into, ``_UNKNOWN`` or ``_CONFLICT``; ``None`` when it is no such pointer."""
        if isinstance(node, A.IdentifierNode):
            if node.name in info.pointers:
                return self.bases[(id(info), node.name)]
            return node.name if node.name in info.buffers else None
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            target = node.operand
            if isinstance(target, A.ArrayAccessNode):
                return self.base(info, target.array_expr)
            if isinstance(target, A.UnaryOpNode) and target.operator == "*":
                return self.base(info, target.operand)
            return None
        if isinstance(node, A.BinaryOpNode) and node.operator in _STEPS:
            left, right = self.base(info, node.left), self.base(info, node.right)
            if left is not None and right is None:
                return left
            if node.operator == "+" and left is None and right is not None:
                return right
            return None
        if isinstance(node, A.TernaryOpNode):
            sides = [self.base(info, node.true_expr), self.base(info, node.false_expr)]
            return None if None in sides else _merge(*sides)
        return None

    def offset(self, info, node, terms=None, sign="+"):
        """The ``(sign, int term)`` pairs of the element offset the pointer expression ``node`` points at."""
        terms = [] if terms is None else terms
        if isinstance(node, A.IdentifierNode):
            if node.name in info.pointers:
                terms.append((sign, A.IdentifierNode(node.name)))
        elif isinstance(node, A.UnaryOpNode):
            target = node.operand
            if isinstance(target, A.ArrayAccessNode):
                self.offset(info, target.array_expr, terms, sign)
                terms.append((sign, _int(target.index_expr)))
            else:
                self.offset(info, target.operand, terms, sign)
        elif isinstance(node, A.BinaryOpNode):
            on_left = self.base(info, node.left) is not None
            pointer, step = (
                (node.left, node.right) if on_left else (node.right, node.left)
            )
            self.offset(info, pointer, terms, sign)
            flipped = "-" if sign == "+" else "+"
            terms.append((sign if node.operator == "+" else flipped, _int(step)))
        else:
            choice = A.TernaryOpNode(
                node.condition,
                _sum(self.offset(info, node.true_expr)),
                _sum(self.offset(info, node.false_expr)),
            )
            terms.append((sign, choice))
        return terms

    def top(self, info, node):
        """The outermost pointer expression that contains the pointer expression ``node``."""
        while True:
            parent = info.parents.get(id(node))
            grand = info.parents.get(id(parent)) if parent is not None else None
            if (
                isinstance(parent, (A.BinaryOpNode, A.TernaryOpNode))
                and node is not getattr(parent, "condition", None)
                and self.base(info, parent) is not None
            ):
                node = parent
            elif (
                isinstance(grand, A.UnaryOpNode)
                and grand.operator == "&"
                and (
                    isinstance(parent, A.ArrayAccessNode)
                    and parent.array_expr is node
                    or isinstance(parent, A.UnaryOpNode)
                    and parent.operator == "*"
                )
            ):
                node = grand
            else:
                return node

    # Uses ------------------------------------------------------------------------------------------------------

    def classify(self, info, pointer):
        """``(kind, pointer, context)`` for the outermost pointer expression ``pointer``."""
        parent = info.parents.get(id(pointer))
        kind = None
        if isinstance(parent, A.UnaryOpNode) and parent.operator == "*":
            kind = "load"
        elif isinstance(parent, A.UnaryOpNode) and parent.operator in _INCREMENTS:
            kind = "step" if isinstance(pointer, A.IdentifierNode) else None
        elif isinstance(parent, A.ArrayAccessNode) and parent.array_expr is pointer:
            kind = "index"
        elif isinstance(parent, A.PointerAccessNode) and parent.pointer_expr is pointer:
            kind = "member"
        elif isinstance(parent, A.VariableNode) and parent.initial_value is pointer:
            # The declaration's own site rewrites its initializer.
            kind = "define" if parent.name in info.pointers else None
        elif isinstance(parent, A.AssignmentNode):
            kind = self.assignment_kind(info, pointer, parent)
        elif isinstance(parent, A.BinaryOpNode) and (
            parent.operator in _COMPARISONS or parent.operator == "-"
        ):
            other = parent.right if parent.left is pointer else parent.left
            kind = "compare" if self.base(info, other) is not None else None
        elif isinstance(parent, A.FunctionCallNode) and any(
            argument is pointer for argument in parent.arguments or []
        ):
            kind = "argument"
        return (kind or "escape", pointer, parent)

    def assignment_kind(self, info, pointer, assignment):
        if assignment.target is pointer:
            if not isinstance(pointer, A.IdentifierNode):
                return None
            if assignment.operator == "=":
                return (
                    "assign" if self.base(info, assignment.value) is not None else None
                )
            if assignment.operator in ("+=", "-="):
                return "step" if self.base(info, assignment.value) is None else None
            return None
        target = assignment.target
        if (
            assignment.value is pointer
            and assignment.operator == "="
            and isinstance(target, A.IdentifierNode)
            and target.name in info.pointers
        ):
            return "define"
        return None

    def callee_parameter(self, call, index):
        """The ``(callee, parameter name)`` of a pointer parameter argument ``index`` of ``call`` binds."""
        callees = self.by_name.get(getattr(call.function, "name", None), [])
        if len(callees) != 1:
            return None
        callee = callees[0]
        for name, position in callee.parameter_index.items():
            if position == index:
                return callee, name
        return None

    def sites(self, info):
        """Every use and declaration of ``info``'s pointers, the deepest first and the declarations last."""
        found, seen = [], set()
        for node in function_body_nodes(info.function):
            if isinstance(node, A.IdentifierNode) and node.name in info.pointers:
                pointer = self.top(info, node)
                if id(pointer) not in seen:
                    seen.add(id(pointer))
                    found.append(self.classify(info, pointer))
        # A buffer passed straight to a pointer parameter names no pointer of this function.
        for node in function_body_nodes(info.function):
            if not isinstance(node, A.FunctionCallNode):
                continue
            for index, argument in enumerate(node.arguments or []):
                if id(argument) not in seen and self.callee_parameter(node, index):
                    seen.add(id(argument))
                    found.append(("argument", argument, node))
        found.sort(key=lambda site: -info.depths.get(id(site[2]), 0))
        found.extend(
            ("declaration", d, None)
            for d in info.declarations
            if d.name in info.pointers
        )
        found.extend(
            ("parameter", p, None) for p in info.parameters if p.name in info.pointers
        )
        return found

    # Settling the buffers ----------------------------------------------------------------------------------------

    def mark(self, info, name, base):
        """Merge ``base`` into the buffer of ``info``'s pointer ``name``; return whether that changed it."""
        key = (id(info), name)
        if isinstance(base, str):
            known = info.buffers.get(base)
            if known is None or not _same_type(info.pointers[name], known[0]):
                base = _CONFLICT
        merged = _merge(self.bases[key], base)
        if merged is self.bases[key] or merged == self.bases[key]:
            return False
        self.bases[key] = merged
        return True

    def blame(self, info, node):
        changed = False
        for name in sorted(info.pointer_names(node)):
            changed |= self.mark(info, name, _CONFLICT)
        return changed

    def check(self, info, site):
        kind, node, context = site
        if kind == "escape":
            return self.blame(info, node)
        if kind == "declaration":
            if node.initial_value is None:
                return False
            return self.mark(info, node.name, self.base(info, node.initial_value))
        if kind == "assign":
            return self.mark(info, node.name, self.base(info, context.value))
        if kind == "argument":
            return self.check_argument(info, node, context)
        if kind == "compare":
            other = context.right if context.left is node else context.left
            if _merge(self.base(info, node), self.base(info, other)) is _CONFLICT:
                return self.blame(info, node) | self.blame(info, other)
        return False

    def check_argument(self, info, node, call):
        index = next(i for i, a in enumerate(call.arguments) if a is node)
        found = self.callee_parameter(call, index)
        if found is None:
            return self.blame(info, node)
        callee, parameter = found
        base = self.base(info, node)
        if isinstance(base, str) and not info.buffers[base][1]:
            # The helper cannot name a buffer the caller receives as a parameter.
            base = _CONFLICT
        changed = self.mark(callee, parameter, base)
        if self.bases[(id(callee), parameter)] is _CONFLICT:
            changed |= self.blame(info, node)
        return changed

    def settle(self):
        """Give each pointer its buffer or ``_CONFLICT``, and return each function's sites."""
        sites = {id(info): self.sites(info) for info in self.functions}
        changed = True
        while changed:
            changed = False
            for info in self.functions:
                for site in sites[id(info)]:
                    changed |= self.check(info, site)
        return sites

    def settled(self, info, name):
        return self.bases[(id(info), name)] not in (_UNKNOWN, _CONFLICT)

    # Rewriting ---------------------------------------------------------------------------------------------------

    def rewrite(self, sites):
        for info in self.functions:
            for kind, node, context in sites[id(info)]:
                # A ``define`` is rewritten by its declaration or assignment, and with every pointer settled, no
                # use escapes.
                if kind != "define":
                    self.lower(info, kind, node, context)

    def lower(self, info, kind, node, context):
        if kind == "parameter":
            node.param_type = A.PrimitiveType("int")
        elif kind == "declaration":
            node.var_type = node.vtype = A.PrimitiveType("int")
            if node.initial_value is not None:
                node.initial_value = _sum(self.offset(info, node.initial_value))
        elif kind == "step":
            if isinstance(context, A.AssignmentNode):
                _replace(context, context.value, _int(context.value))
        elif kind == "assign":
            _replace(context, context.value, _sum(self.offset(info, context.value)))
        elif kind in ("argument", "compare"):
            _replace(context, node, _sum(self.offset(info, node)))
        else:
            buffer = self.base(info, node)
            offset = _sum(self.offset(info, node))
            if kind == "index":
                offset = _sum([("+", offset), ("+", _int(context.index_expr))])
            element = _element(buffer, offset)
            if kind == "member":
                element = A.MemberAccessNode(element, context.member)
            _replace(info.parents[id(context)], context, element)


def _has_pointer_declarations(program):
    for function in program_function_nodes(program):
        for parameter in function.parameters or []:
            if _pointer_type(parameter, "param_type") is not None:
                return True
        for node in function_body_nodes(function):
            if isinstance(node, A.VariableNode) and _pointer_type(node, "var_type"):
                return True
    return False


def lower_slang_buffer_pointer_offsets(ast):
    """Return a copy of ``ast`` in which each pointer is an ``int`` offset into its storage buffer.

    When one pointer of the program cannot be lowered, ``ast`` is returned unchanged, and every pointer is refused.
    """
    if not isinstance(getattr(ast, "functions", None), list):
        return ast
    if not _has_pointer_declarations(ast):
        return ast
    program = deepcopy(ast)
    lowering = _Lowering(program)
    sites = lowering.settle()
    keys = [(info, name) for info in lowering.functions for name in info.pointers]
    if not keys or not all(lowering.settled(info, name) for info, name in keys):
        return ast
    lowering.rewrite(sites)
    return program
