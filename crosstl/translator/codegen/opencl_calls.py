"""Calls of program functions in the OpenCL C emitter: how each argument reaches its parameter.

An ``out`` or ``inout`` parameter is a pointer (OpenCL C 3.0 section 6.8). A value without an address of its type
(a lane or swizzle of a vector, a packed structure member) is copied into a variable of the kernel or function before
the call and back after it, the order GLSL 4.60 section 6.1.1 gives such arguments.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.memory_places import root_name
from ..semantics.rewrite import is_pure
from .opencl_layouts import unpack
from .opencl_names import cl_name
from .opencl_pointer_writes import written_pointer_parameters
from .opencl_refusals import refuse
from .opencl_types import CLType, declaration
from .wgsl_parameter_lowering import disjoint_lvalues

__all__ = ["OpenCLCallMixin"]


class OpenCLCallMixin:
    """Renders calls of program functions and the variables they need."""

    def temporary(self, node, role, t, *, array_address=""):
        """A variable of the function being written that serves ``node`` alone."""
        key = (id(node), role)
        if key not in self.temporaries:
            # The node is kept so that no later one has its identity.
            name = f"cgl_{role}{len(self.temporaries)}"
            # An array parameter already decays to a pointer to its first
            # element. Parentheses keep the inner dimensions of a row.
            if array_address:
                # Qualify the array storage, even when each element is itself a pointer.
                decl = declaration(t.element, f"{array_address} (*{name})")
            else:
                decl = declaration(t, name)
            self.temporaries[key] = (name, decl, node)
        return self.temporaries[key][0]

    def temporary_lines(self, indent):
        return [f"{indent}{decl};" for _name, decl, _node in self.temporaries.values()]

    def user_call(self, name, arguments, node=None):
        """The text and type of a call of the program function ``name``."""
        return_type = self.signatures[name][0]
        if return_type.kind == "array":
            result = self.temporary(node, "array", return_type)
            text = self.call_text(name, arguments, result=result)
            return f"({text}, {result})", return_type
        return self.call_text(name, arguments, node=node), return_type

    def call_text(self, name, arguments, result=None, node=None):
        """The call of the function ``name``, which writes an array it returns to ``result``."""
        return_type, parameters = self.signatures[name]
        if len(arguments) != len(parameters):
            refuse(
                f"function: '{name}' takes {len(parameters)} arguments, not {len(arguments)}"
            )
        texts, before, after = [], [], []
        for index, (argument, parameter) in enumerate(zip(arguments, parameters)):
            source_name, _, t, mode = parameter
            if t.kind in ("image", "sampler"):
                texts.append(self.image_argument(name, argument, t))
            elif t.kind == "pointer":
                what = f"the pointer argument of '{name}'"
                if self.pointer_writes is None:
                    self.pointer_writes = written_pointer_parameters(self.functions)
                reads = (name, index) not in self.pointer_writes
                pointer = self.pointer_as(argument, t, what, reads)
                if mode == "inout":
                    pointer = self._pointer_reference(argument, pointer, t, before)
                texts.append(pointer)
            else:
                if mode in ("in", "copy"):
                    text = self._value_argument(name, argument, parameter)
                else:
                    text = self._reference_argument(
                        name,
                        argument,
                        t,
                        mode,
                        self.reference_spaces.get((name, source_name), ""),
                        before,
                        after,
                        parameter=source_name,
                    )
                if t.kind == "array":
                    text = self._array_argument(
                        name, arguments, index, text, before, after
                    )
                texts.append(text)
        for resource in self.captures[name]:
            texts.append(self._captured_argument(name, resource))
        if result is not None:
            texts.append(result)
        text = f"{cl_name(name)}({', '.join(texts)})"
        if not before and not after:
            return text
        if return_type.kind in ("void", "array"):
            return f"({', '.join([*before, text, *after])})"
        returned = self.temporary(node, "result", return_type)
        steps = [*before, f"{returned} = {text}", *after, returned]
        return f"({', '.join(steps)})"

    def _overlaps_output(self, name, argument, arguments):
        """Can a value-result parameter change this private array during the call?"""
        root = root_name(argument)
        symbol = self.lookup(root) if root is not None else None
        if (
            symbol is None
            or symbol.kind not in ("local", "private", "param", "array_input")
            or symbol.space
            or symbol.type.kind not in ("array", "struct")
        ):
            return False
        # Distinct constant indices and fields can stay direct. Union views
        # can share bytes even when reached through different members.
        parameters = self.signatures[name][1]
        return any(
            mode in ("inout", "out")
            and t.kind != "pointer"
            and not self.reference_spaces.get((name, source))
            and root_name(other) == root
            and (self.union_layouts or not disjoint_lvalues(argument, other))
            for (source, _, t, mode), other in zip(parameters, arguments)
        )

    def _array_argument(self, name, arguments, index, text, before, after):
        """Pass an independent array value when aliasing or address spaces require it."""
        argument = arguments[index]
        _, _, t, mode = self.signatures[name][1][index]
        root = root_name(argument)
        symbol = self.lookup(root) if root is not None else None
        buffer = symbol is not None and symbol.kind == "buffer"
        if not buffer:
            # Written inputs already have a private copy inside the callee.
            if mode == "copy" or not (
                self._captures_private(name, argument)
                or (mode == "in" and self._overlaps_output(name, argument, arguments))
            ):
                return text

        # A fixed-size array in a buffer cannot decay to a private pointer.
        # Cross the address-space boundary only for the actual buffer member.
        copy = self.temporary(argument, "argument", t)
        if mode in ("out", "inout"):
            space = "__global" if buffer else "__private"
            saved = self.temporary(argument, "address", t, array_address=space)
            before.append(f"{saved} = {text}")
            write = self.array_copy_helper(t, "store" if buffer else "copy")
            after.append(f"{write}({saved}, {copy})")
            text = saved
        if mode != "out":
            op = "copy"
            if buffer:
                op = "load_volatile" if symbol.type.volatile else "load"
            read = self.array_copy_helper(t, op)
            before.append(f"{read}({copy}, {text})")
        return copy

    def _pointer_reference(self, argument, text, t, before):
        """The address of the pointer ``argument``, which the called function may move."""
        place = isinstance(
            argument, (A.IdentifierNode, A.MemberAccessNode, A.ArrayAccessNode)
        )
        if place and self.expression(argument)[1] == t:
            return f"&{self.lvalue(argument)[0]}"
        # An array or a computed address is no variable that the function could move.
        copy = self.temporary(argument, "pointer", t)
        before.append(f"{copy} = {text}")
        return f"&{copy}"

    def _value_argument(self, name, argument, parameter):
        source_name, _, t, mode = parameter
        if t.kind != "array":
            return self.typed(argument, t)
        text, source = self.expression(argument)
        if source != t:
            refuse(f"function: an argument of '{name}' is not its array type")
        root = argument
        while isinstance(root, (A.ArrayAccessNode, A.MemberAccessNode)):
            root = (
                root.array_expr
                if isinstance(root, A.ArrayAccessNode)
                else root.object_expr
            )
        symbol = self.lookup(root.name) if isinstance(root, A.IdentifierNode) else None
        if symbol is not None and symbol.kind in ("constant", "uniform"):
            # Neither local nor generic pointers can address __constant memory.
            refuse(
                f"function: an array in __constant memory is passed to '{name}' by value"
            )
        key = name, source_name
        if symbol is not None and symbol.kind == "array_input":
            self.forwarded_references.setdefault(self.current_function, set()).add(
                (root.name, key)
            )
        else:
            shared = symbol is not None and symbol.kind == "shared"
            if shared and mode == "in" and root.name in self.captures[name]:
                # Captures include those of callees. A separate reference to the
                # same storage could change the value before the helper reads it.
                refuse(
                    f"function: shared array '{source_name}' of '{name}' may alias a write"
                )
            self._record_reference_space(key, "__local" if shared else "")
        return text

    def _array_parameter_space(self, name, source, mode):
        """An unqualified array formal decays to a private pointer, even with generic addresses enabled."""
        space = self.reference_spaces.get((name, source), "")
        if space == "":
            return ""
        if mode == "in":
            # Direct writes use the existing private copy. Do not lend a shared array
            # when the callee might also write through another path to its storage.
            if self.pointer_writes is None:
                self.pointer_writes = written_pointer_parameters(self.functions)
            if any(
                other_mode != "copy" and (name, index) in self.pointer_writes
                for index, (_, _, _, other_mode) in enumerate(self.signatures[name][1])
            ):
                refuse(
                    f"function: shared array '{source}' of '{name}' may alias a write"
                )
        return space or "__generic"

    def _record_reference_space(self, key, actual):
        """An empty space denotes private storage. Conflicting calls require a generic address."""
        if self.inferred_reference_spaces.setdefault(key, actual) != actual:
            self.inferred_reference_spaces[key] = None

    def _finish_reference_spaces(self, callee_order):
        # The callers of a helper must agree before it can forward an address.
        # An uncalled helper still needs a valid definition, so an unknown
        # address prevents its callee from specializing that parameter.
        if self.forwarded_references:
            for caller in reversed(callee_order):
                for source, target in self.forwarded_references.get(caller, ()):
                    actual = self.inferred_reference_spaces.get((caller, source), "")
                    self._record_reference_space(target, actual)
        self.reference_spaces.update(self.inferred_reference_spaces)

    def _captured_value(self, name, argument, own_space):
        """Keep a value-result parameter separate from the helper's captures."""
        captures = self.captures[name]
        if own_space in ("__local", "__global"):
            # The same helper can receive different buffers or shared arrays.
            # Keep the formal private across calls to avoid requiring generic
            # pointers when one of those arguments aliases a capture.
            kind = "shared" if own_space == "__local" else "buffer"
            return any(self.resources[key].kind == kind for key in captures)
        return self._captures_private(name, argument)

    def _captures_private(self, name, argument):
        root = root_name(argument)
        return root in self.captures[name] and self.resources[root].kind == "private"

    def _reference_argument(
        self, name, argument, t, mode, space, before, after, *, parameter=None
    ):
        """The address passed to an ``out`` or ``inout`` parameter of type ``t``."""
        qualifiers = {}
        text, source, own_space = self.lvalue(argument, qualifiers)
        if qualifiers.get("const"):
            refuse(f"function: the {mode} argument of '{name}' is read-only")
        if own_space == "__constant":
            refuse(f"function: a constant passed to the {mode} parameter of '{name}'")
        lane = self._is_vector_lane(argument)
        volatile = bool(qualifiers.get("volatile"))
        # A helper can access the same variable through an implicit capture,
        # including in a nested call. Its value-result parameter must stay
        # independent until copy-out (GLSL 4.60 section 6.1.1).
        value_result = parameter is not None and not space
        if value_result:
            # A helper can write its own input array through an output
            # parameter without assigning to it directly in its body.
            root = root_name(argument)
            symbol = self.lookup(root) if root is not None else None
            if symbol is not None and symbol.kind == "array_input":
                self.forwarded_array_writes.add(root)
        captured = (
            value_result
            and t.kind in ("value", "struct", "matrix")
            and self._captured_value(name, argument, own_space)
        )
        if value_result and t.kind == "value":
            # The callee sees the address of a private temporary for a value
            # copied in or out, even if the actual argument is a buffer member.
            copied = source.packed or lane or volatile or captured
            key = name, parameter
            if (
                not copied
                and not own_space
                and self.current_function is not None
                and isinstance(argument, A.IdentifierNode)
                and self.lookup(argument.name).kind == "out"
            ):
                self.forwarded_references.setdefault(self.current_function, set()).add(
                    (argument.name, key)
                )
            else:
                actual = (
                    own_space
                    if not copied and own_space in ("__global", "__local")
                    else ""
                )
                self._record_reference_space(key, actual)
        if source.packed or lane:
            if space:
                refuse(
                    f"function: '{name}' takes a reference to device memory, and its argument has no address"
                )
            if not is_pure(argument):
                refuse(
                    f"function: the {mode} argument of '{name}' has side effects and is read twice"
                )
            plain = unpack(text, source)[1]
            if plain != t or t.kind == "array":
                refuse(
                    f"function: the {mode} argument of '{name}' does not have the parameter's type"
                )
            copy = self.temporary(argument, "argument", t)
            if mode != "out":
                before.append(f"{copy} = {self.expression(argument)[0]}")
            after.append(self.stored(argument, copy, t))
            return f"&{copy}"
        if source != t:
            refuse(
                f"function: the {mode} argument of '{name}' does not have the parameter's type"
            )
        if space and own_space != space:
            refuse(
                f"function: the {mode} argument of '{name}' is not in the memory its parameter refers to"
            )
        if volatile or captured:
            if space or t.kind == "array":
                refuse(
                    f"function: the {mode} argument of '{name}' would discard volatile memory access"
                )
            # Save the actual address once. Keep any volatile access in the caller.
            pointer = CLType("pointer", element=t, space=own_space, volatile=volatile)
            saved = self.temporary(argument, "address", pointer)
            copy = self.temporary(argument, "argument", t)
            before.append(f"{saved} = &{text}")
            if mode != "out":
                before.append(f"{copy} = *{saved}")
            after.append(f"*{saved} = {copy}")
            return f"&{copy}"
        return text if t.kind == "array" else f"&{text}"

    def stored(self, target, text, t):
        """The assignment of the plain value ``text`` of type ``t`` to the assignable ``target``."""
        self.push_scope()
        self.declare_symbol("cgl_stored", text, t, "")
        value, _t = self.assignment(
            A.AssignmentNode(target, A.IdentifierNode("cgl_stored"))
        )
        self.pop_scope()
        return value

    def _captured_argument(self, name, resource):
        for source in sorted(self.resources[resource].names):
            symbol = self.lookup(source)
            if symbol is None or symbol.kind not in (
                "buffer",
                "uniform",
                "shared",
                "private",
                "image",
            ):
                refuse(
                    f"function: '{name}' reads the resource '{source}', which is hidden here"
                )
        return self.resources[resource].capture_argument(
            self.current_function is not None
        )
