"""Concrete member functions for the member templates of CUDA and HIP structures.

``struct Add { template <typename T> T operator()(T a, T b) const { return a + b; } };`` declares a family of member
functions ([temp.mem]). CrossGL has no member functions, let alone generic ones, so :class:`MemberTemplates` adds the
member function that each call takes to the structure: ``f_float`` for a named function, and one more overload for an
operator, which its operands select. The parameters are bound as for a function template. A structure's own function
that is no template goes before its templates ([over.match.best]).
"""

from __future__ import annotations

import copy
import re

from ..common_ast import FunctionCallNode, FunctionNode, MemberAccessNode
from .function_templates import template_parameters
from .keyword_renames import unused_identifier_name
from .record_types import parameter_type

__all__ = ["MemberTemplates", "member_templates"]

_TEMPLATED = re.compile(r"\s*(?P<base>[A-Za-z_]\w*)\s*<(?P<arguments>.*)>\s*", re.S)
_QUALIFIED = re.compile(r"(?P<owner>\w+)::(?P<member>[A-Za-z_]\w*(?:\s*<.*>)?)", re.S)


def member_templates(record):
    """``(functions, template)`` of each member template of ``record``: the list its instances go to, and itself."""
    found = []
    for field, target in (("members", "members"), ("method_templates", "methods")):
        for item in getattr(record, field, None) or []:
            if (
                isinstance(item, FunctionNode)
                and template_parameters(item)
                and item.body is not None
            ):
                static = target == "methods" and "static" in (item.qualifiers or [])
                found.append(
                    (getattr(record, "static_methods" if static else target), item)
                )
    return found


def _plain(text, owner):
    return owner.canonical(re.sub(r"\b(?:const|volatile)\b|&", " ", text).strip())


class MemberTemplates:
    """The member templates of the structures of a program; ``owner`` instantiates its function templates."""

    def __init__(self, owner):
        self.owner = owner
        self.records, self.made, self.instances = {}, {}, set()

    def declare(self, record):
        """Take in the member templates of the structure ``record``."""
        templates = member_templates(record)
        if templates:
            self.records[str(record.name)] = record, templates

    def rewrite_call(self, node, function):
        """Name the member function that the call ``node`` in ``function`` takes, when a template gives it."""
        if not self.records or not isinstance(node, FunctionCallNode):
            return
        types, name = self.owner.types, node.name
        if isinstance(name, MemberAccessNode):
            record, member = (
                self.record(types.type_of(name.object, function)),
                name.member,
            )
        elif not isinstance(name, str):
            return
        elif (match := _QUALIFIED.fullmatch(name)) is not None:
            record, member = match["owner"], match["member"]
        elif (record := self.record(types.declared_type(name, function))) is not None:
            member = "operator()"
        else:
            record, member = types.owner_of(function), name
        if record not in self.records:
            return
        made = self.instance(record, str(member), node.args or [], function)
        if made is None or member == "operator()":
            return
        if isinstance(name, MemberAccessNode):
            name.member = made
        else:
            node.name = name.replace(str(member), made) if "::" in name else made

    @staticmethod
    def record(text):
        words = re.findall(
            r"[A-Za-z_]\w*", re.sub(r"\b(?:const|volatile)\b", " ", text or "")
        )
        return words[0] if len(words) == 1 else None

    def takes_own(self, record, name, arguments, function):
        """Whether a member function that is no template takes ``arguments`` as well as a template would."""
        types = self.owner.types
        given = [types.type_of(item, function) for item in arguments]
        return any(
            id(item) not in self.instances
            and len(item.params or []) == len(arguments)
            and all(
                text is None
                or _plain(parameter, self.owner) == _plain(text, self.owner)
                for parameter, text in zip(
                    map(parameter_type, item.params or []), given
                )
            )
            for item in types.methods.get(record, {}).get(name, ())
        )

    def instance(self, record, member, arguments, function):
        """The name of the member function of ``record`` that ``member(arguments)`` calls, or ``None``."""
        match = _TEMPLATED.fullmatch(member)
        name = match["base"] if match and not member.startswith("operator") else member
        given = self.owner.explicit(match) if match and name != member else []
        struct, templates = self.records[record]
        if not given and self.takes_own(record, name, arguments, function):
            return None
        found = [
            (functions, item, bound)
            for functions, declared in templates
            if str(declared.name) == name
            for item in self.owner.written_out(declared, given, arguments)
            if len(item.params or []) == len(arguments)
            for bound in [self.owner.bind(item, given, arguments, function)]
            if bound is not None
        ]
        if len(found) != 1:
            return None
        functions, template, bound = found[0]
        key = (id(template), tuple(map(self.owner.canonical, bound)))
        if key in self.made:
            return self.made[key]
        spelled = name
        if not name.startswith("operator"):
            spelled = re.sub(r"\W+", "_", "_".join([name, *bound])).strip("_")
            if spelled in self.owner.taken:
                spelled = unused_identifier_name(spelled, self.owner.taken)
            self.owner.taken.add(spelled)
        self.made[key] = spelled
        clone = copy.deepcopy(template)
        clone.name, clone.template_parameters = spelled, None
        names = [item.name for item in template_parameters(template)]
        values = dict(zip(names, bound))
        self.owner.keep_value_types(clone, template, values)
        self.owner.substitute(clone, values)
        clone.return_type = self.owner.records.resolve(str(clone.return_type))
        self.owner.records.rewrite(clone.params)
        functions.append(clone)
        self.instances.add(id(clone))
        self.owner.add_member(struct, clone)
        return spelled
