"""Link a CrossGL trait and a concrete payload for Slang's createDynamicObject.

The host must pass ``-conformance Payload:Interface=0`` when compiling the
shader. Dynamic IDs or raw bits would require a mapping outside the source.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.slang_dynamic_objects import METHOD, TRAITS, signature

_CALL = re.compile(
    r"createDynamicObject<\s*([A-Za-z_]\w*)\s*(?:,\s*([A-Za-z_]\w*)\s*)?>"
)


class SlangDynamicObjects:
    """Only declarations actually used as dynamic objects become Slang interfaces."""

    def __init__(self, program=None):
        self.interfaces = {}
        self.conformances = {}
        self.methods = {}
        traits = getattr(program, "annotations", {}).get(TRAITS)
        if not traits:
            return
        helpers = {}
        for function in program.functions or ():
            if getattr(function, "name", None) == "createDynamicObject":
                return
            method = function.get_annotation(METHOD)
            if method:
                owner, name = method
                helpers.setdefault((owner, name), []).append(function)
        wanted = {}
        for call in program.walk():
            if isinstance(call, A.FunctionCallNode):
                match = _CALL.fullmatch(call_name(call))
                if match and match[1] in traits:
                    owners = wanted.setdefault(match[1], set())
                    if match[2]:
                        owners.add(match[2])
        for interface, owners in wanted.items():
            candidates = owners or {owner for owner, _ in helpers}
            matches = []
            for owner in candidates:
                methods = self._methods(owner, traits[interface], helpers)
                if methods:
                    matches.append((owner, *methods))
            # The linker assigns type ID zero to one concrete implementation.
            if len(matches) == 1 and len(owners) <= 1:
                owner, declarations, bodies = matches[0]
                self.interfaces[interface] = (
                    f"interface {interface}\n{{\n{declarations}}}\n\n"
                )
                self.conformances.setdefault(owner, []).append(interface)
                self.methods.setdefault(owner, {}).update(bodies)

    @staticmethod
    def _methods(owner, methods, helpers):
        bodies = {}
        declarations = []
        for name, expected in methods.items():
            implementations = [
                f
                for f in helpers.get((owner, name), ())
                if f.body is not None and signature(f, owner) == expected
            ]
            if len(implementations) != 1:
                return
            result, arguments = expected
            params = ", ".join(f"{kind} arg{i}" for i, kind in enumerate(arguments))
            args = ", ".join(["this", *(f"arg{i}" for i in range(len(arguments)))])
            declaration = f"{result} {name}({params})"
            declarations.append(f"    {declaration};\n")
            bodies[declaration] = (
                f"{declaration} {{ return {implementations[0].name}({args}); }}"
            )
        return "".join(declarations), bodies

    def bases(self, owner):
        names = self.conformances.get(owner)
        return " : " + ", ".join(names) if names else ""

    def members(self, owner, indent):
        return "".join(
            f"{indent}{text}\n" for text in self.methods.get(owner, {}).values()
        )

    @staticmethod
    def handles(callee, user_functions):
        """Leave overloads supplied by the program to the ordinary call generator."""
        return (
            isinstance(callee, str)
            and (
                callee == "createDynamicObject"
                or callee.startswith("createDynamicObject<")
            )
            and "createDynamicObject" not in user_functions
        )

    def call(self, generator, callee, args):
        match = _CALL.fullmatch(callee)
        if not match or len(args) != 2:
            return generator.refuse_lowering(
                "createDynamicObject needs an interface type, a type ID and a typed payload"
            )
        interface, owner = match.groups()
        tag, payload = args
        if (
            not isinstance(tag, A.LiteralNode)
            or getattr(tag.literal_type, "name", None) not in {"uint", "int"}
            or tag.value != 0
        ):
            return generator.refuse_lowering(
                "createDynamicObject needs a literal type ID of zero"
            )
        actual = generator.expression_result_type(payload)
        owner = owner or actual
        if interface not in self.conformances.get(owner, ()):
            return generator.refuse_lowering(
                f"createDynamicObject needs one read-only implementation of '{interface}' on '{owner}'"
            )
        if actual != owner:
            return generator.refuse_lowering(
                f"createDynamicObject needs a '{owner}' payload"
            )
        return f"{callee}(0u, {generator.generate_expression(payload)})"
