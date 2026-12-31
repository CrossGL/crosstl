"""Concrete structures for the class templates of CUDA and HIP programs.

CrossGL has no structure whose member functions, operators and array extents depend on parameters, so
``template <typename T, int N> struct Vec { T v[N]; ... }`` had no form in any target. :class:`RecordTemplates`
instantiates a class template as C++ does ([temp.inst]): each list of arguments that the program names, in a
declaration, a cast, a constructor call or another template, gives one structure, named ``Vec_float_3``, with the
parameters replaced in its members and member functions. An explicit specialization ([temp.expl.spec]) or the one
partial specialization that matches ([temp.class.spec.match]) takes the place of the primary template.

:mod:`.template_instances` drives this together with the function templates, because each kind can name the other. A
name whose arguments are not known keeps its text, and the importer then refuses the undeclared type.

The types that a structure declares, ``typedef T value_type;``, have no form in CrossGL either. ``S::value_type`` and,
inside ``S``, ``value_type`` become the type they name. So does an alias template, ``template <typename T> using V = ...``.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    FunctionNode,
    StructNode,
    SwitchNode,
    TypeAliasNode,
    VariableNode,
)
from .array_extents import fold_integer_constant
from .function_constants import member_scope
from .function_templates import _split_top_level, template_parameters
from .integer_types import TypedText
from .keyword_renames import unused_identifier_name
from .member_templates import member_templates
from .record_types import base_names, walk
from .type_calls import write_type_calls
from .type_traits import fold_traits, has_constexpr_branches, keep_chosen_branches

__all__ = ["RecordTemplates", "is_record_template", "strip_declarator"]

_LISTS = ("structs", "typedefs", "global_variables", "statements")
_FIXED_FIELDS = frozenset(
    {"member", "component", "builtin_name", "op", "operator", "template_parameters"}
)
_NAME = re.compile(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*")
_LITERAL = re.compile(r"-?\d+[uU]?|true|false")
_MEMBER_TYPE = re.compile(r"(?<![\w:])(?P<owner>[A-Za-z_]\w*)\s*::\s*(?P<name>\w+)\b")
# A name that is no member of an object or of a class.
_LOCAL_NAME = re.compile(r"(?<![\w.:])(?<!->)[A-Za-z_]\w*")
_MAX_INSTANCES = 512


def is_record_template(item):
    """Whether ``item`` is a class template or one of its specializations."""
    return isinstance(item, StructNode) and (
        bool(template_parameters(item)) or "<" in str(item.name)
    )


def strip_declarator(text):
    """``("Vec<T, N>", 1)`` for ``const Vec<T, N>*``: the type without qualifiers, and its levels of pointers."""
    text = re.sub(r"\b(?:const|volatile|typename|struct|class|restrict)\b", " ", text)
    text = re.sub(r"\b__restrict(?:__)?\b", " ", text).strip()
    levels = 0
    while text and text[-1] in "*&":
        levels += text[-1] == "*"
        text = text[:-1].rstrip()
    return " ".join(text.split()), levels


def _closing(text, start):
    """The index after the ``>`` that closes the ``<`` at ``start``, or ``None``."""
    depth = nested = 0
    for index in range(start, len(text)):
        character = text[index]
        if character in "([{":
            nested += 1
        elif character in ")]}":
            nested -= 1
        elif nested:
            continue
        elif character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _split_name(name):
    """``("Vec", ["float", "3"])`` for ``Vec<float, 3>``."""
    base, _, rest = str(name).partition("<")
    end = rest.rfind(">")
    return base.strip(), [
        item.strip() for item in _split_top_level(rest[:end]) if item.strip()
    ]


def _member_templates(struct):
    return [function for _functions, function in member_templates(struct)]


def rewrite_text(node, change, *, record_names=None):
    """Apply ``change`` to every type, name and expression that ``node`` keeps as text, except in member templates.

    An alias that a block declares for one of ``record_names`` becomes that structure: the readers of types know the
    aliases of the program only.
    """
    seen = set()
    aliases = {}

    def named(match):
        return aliases.get(match[0]) or match[0]

    def record_target(item):
        # A non-record declaration also shadows a record of the same name.
        # Remember that shadow through any subsequent chain of aliases.
        if item.array_sizes or getattr(item, "declarator_type_suffix", ""):
            return None
        name = item.alias_type
        if name in aliases:
            return aliases[name]
        return name if name in record_names else None

    def rewrite_block(items, *, case_body=False):
        nonlocal aliases
        # The alias starts after its declaration, and ends with this block.
        outer = aliases
        for index, item in enumerate(items):
            if case_body and isinstance(item, list):
                # The parsers keep grouped declarations inside a case as a list.
                # A nested block instead has its own BlockNode.
                rewrite_block(item, case_body=True)
                continue
            declares = isinstance(item, (TypeAliasNode, VariableNode))
            if declares and aliases.get(item.name):
                aliases = {**aliases, item.name: None}
            items[index] = changed(item)
            if isinstance(item, TypeAliasNode):
                aliases = {**aliases, item.name: record_target(item)}
        if not case_body:
            aliases = outer

    def changed(value):
        nonlocal aliases
        if isinstance(value, TypedText):
            # The value of a template parameter is no name.
            return value
        if isinstance(value, str):
            if aliases and not value.startswith('"'):
                value = _LOCAL_NAME.sub(named, value)
            return change(value)
        if value is None:
            return None
        if isinstance(value, list):
            if not record_names:
                value[:] = [changed(item) for item in value]
            else:
                rewrite_block(value)
        elif isinstance(value, tuple):
            return tuple(changed(item) for item in value)
        elif isinstance(value, dict):
            for key, item in value.items():
                value[key] = changed(item)
        elif hasattr(value, "__dict__") and id(value) not in seen:
            seen.add(id(value))
            if value is not node and template_parameters(value):
                return value
            if (
                record_names
                and isinstance(value, SwitchNode)
                and getattr(value, "ordered_cases", None) is not None
            ):
                # A label does not open a scope. Traverse the shared bodies once in source order,
                # including a default label before another case.
                value.expression = changed(value.expression)
                outer = aliases
                for case in value.ordered_cases:
                    case.value = changed(case.value)
                    rewrite_block(case.body, case_body=True)
                aliases = outer
                return value
            for field, item in vars(value).items():
                if field in _FIXED_FIELDS:
                    continue
                made = changed(item)
                if made is not item and made != item:
                    setattr(value, field, made)
        return value

    changed(node)


def _asks(member):
    """Whether the data member ``member`` holds a name of the standard library, such as a trait."""
    return any(
        isinstance(value, str) and "std::" in value
        for node in walk(member)
        for value in vars(node).values()
    )


def _replaced(text, own):
    """``text`` with the types ``own`` in place of their unqualified names."""
    if text.startswith('"') or not own:
        return text
    names = "|".join(map(re.escape, own))
    return re.sub(
        rf"(?<![\w.:])(?:{names})\b(?!\s*::)", lambda match: own[match[0]], text
    )


def _words(node):
    """Collect the identifiers that rewrite_text can reach, without rewriting the tree."""
    texts, seen, pending = set(), set(), [node]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            texts.add(item)
        elif item is None:
            continue
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif hasattr(item, "__dict__") and id(item) not in seen:
            seen.add(id(item))
            if item is not node and template_parameters(item):
                continue
            for field, value in vars(item).items():
                if field in _FIXED_FIELDS or value is None:
                    continue
                if isinstance(value, str):
                    texts.add(value)
                else:
                    pending.append(value)
    return set(re.findall(r"[A-Za-z_]\w*", "\n".join(texts)))


class RecordTemplates:
    """The class templates of ``program`` and the structures made from them.

    ``owner`` is the pass that instantiates the function templates: it knows the type aliases (``canonical``) and
    the integral constants in scope (``constants``) and is told of each new member function (``added``).
    """

    def __init__(self, program, owner):
        self.owner = owner
        # A fixed argument in a function declaration sees the program's
        # constants. A caller can hide them when it declares its own tiles.
        self.declaration_constants = owner.constants.new_scope()
        self.lists = [
            value
            for value in (getattr(program, name, None) for name in _LISTS)
            if isinstance(value, list)
        ]
        self.functions = [
            value
            for value in (
                getattr(program, name, None) for name in ("functions", "kernels")
            )
            if isinstance(value, list)
        ]
        self.templates, self.special = {}, {}
        self.alias_templates, self.member_types = {}, {}
        for items in self.lists:
            for item in items:
                if isinstance(item, TypeAliasNode) and template_parameters(item):
                    self.alias_templates[str(item.name)] = item
                if not is_record_template(item):
                    continue
                if "<" in str(item.name):
                    self.special.setdefault(_split_name(item.name)[0], []).append(item)
                elif item.members or str(item.name) not in self.templates:
                    # A declaration without a body does not replace the definition.
                    self.templates[str(item.name)] = item
        self.made, self.origins, self.instances = {}, {}, []
        names = "|".join(
            map(re.escape, sorted({**self.templates, **self.alias_templates}))
        )
        self.pattern = re.compile(rf"(?<![\w.])(?:{names})\s*<") if names else None

    def mentions(self, node):
        """Whether ``node`` names a class template."""
        return self.pattern is not None and not (
            {*self.templates, *self.alias_templates}.isdisjoint(_words(node))
        )

    @property
    def active(self):
        """Whether the program has class templates, alias templates or types declared in structures."""
        return self.pattern is not None or bool(self.member_types)

    def declare_types(self, struct):
        """Take the types that ``struct`` declares out of it, and write them where its own declarations name them."""
        nodes = list(getattr(struct, "member_types", None) or [])
        nodes += [
            item for item in struct.members or [] if isinstance(item, TypeAliasNode)
        ]
        nodes = [
            item
            for item in nodes
            if not getattr(item, "array_sizes", None)
            and "(" not in str(item.alias_type)
            and not getattr(item, "declarator_type_suffix", "")
        ]
        own = {}
        for base in base_names(struct):
            own.update(self.member_types.get(self.resolve(base), {}))
        if not nodes and not own:
            return
        for item in nodes:
            own[str(item.name)] = self.resolve(_replaced(str(item.alias_type), own))
        self.member_types[str(struct.name)] = own
        if not hasattr(struct, "member_types") and str(struct.name) not in self.origins:
            # The HIP importer resolves the types of a structure that no template makes, but its member functions leave it.
            for item in struct.members or []:
                if isinstance(item, FunctionNode):
                    rewrite_text(item, lambda text: _replaced(text, own))
            return
        taken = {id(item) for item in nodes}
        struct.member_types = []
        struct.members = [
            item for item in struct.members or [] if id(item) not in taken
        ]
        for item in (struct, *_member_templates(struct)):
            rewrite_text(item, lambda text: _replaced(text, own))

    # Names -------------------------------------------------------------------------------------------------------
    def rewrite(self, node):
        """Name the structure in every use of a class template in ``node``."""
        names = self.owner.types.members if isinstance(node, FunctionNode) else None
        if self.active:
            rewrite_text(node, self.resolve, record_names=names)
        elif names and any(isinstance(item, TypeAliasNode) for item in walk(node.body)):
            rewrite_text(node.body, str, record_names=names)

    def resolve(self, text):
        """``text`` with the structures and types in place of the templates and members that name them."""
        if text.startswith('"') or (
            "typename" not in text and "<" not in text and "::" not in text
        ):
            return text
        # ``typename`` says that the name after it is a type, and changes nothing ([temp.res]p2).
        text = self.instantiated(re.sub(r"\btypename\s+(?=[\w:])", "", text))
        for _level in range(8):
            if "::" not in text:
                break
            named = _MEMBER_TYPE.sub(self.member_type, text)
            if named == text:
                break
            text = self.instantiated(named)
        return text

    def member_type(self, match):
        owner = self.owner.canonical(match["owner"])
        found = self.member_types.get(owner, {}).get(match["name"])
        if found is not None:
            return found
        # ``V::size`` for an alias ``V`` of a structure is a member of the structure.
        return f"{owner}::{match['name']}" if owner in self.origins else match[0]

    def instantiated(self, text):
        if self.pattern is None or "<" not in text or text.startswith('"'):
            return text
        position = 0
        while True:
            match = self.pattern.search(text, position)
            if match is None:
                return text
            opened = match.end() - 1
            end = _closing(text, opened)
            if end is None:
                return text
            inner = self.resolve(text[opened + 1 : end - 1])
            name = text[match.start() : opened].strip()
            given = [
                item.strip()
                for item in _split_top_level(inner)
                if item and item.strip()
            ]
            made = self.instance(name, given) or f"{name}<{inner}>"
            text = text[: match.start()] + made + text[end:]
            position = match.start() + len(made)

    # Instances ---------------------------------------------------------------------------------------------------
    def argument(self, parameter, text):
        """The text of the argument ``text`` for ``parameter``, or ``None`` when its value is not known."""
        text = re.sub(r"^typename\s+", "", text.strip())
        if parameter.is_type or parameter.kind == "template":
            return text
        value = self.owner.value(parameter, text)
        if _LITERAL.fullmatch(value) or _NAME.fullmatch(value):
            return value
        return None

    def arguments(self, template, given):
        parameters = template_parameters(template)
        if len(given) > len(parameters) or any(
            item.pack or not item.name for item in parameters
        ):
            return None
        bound = {}
        for index, parameter in enumerate(parameters):
            text = given[index] if index < len(given) else parameter.default
            if text is None:
                return None
            if index >= len(given):
                text = self.resolve(self.owner.replace_words(text, bound))
            text = self.argument(parameter, text)
            if text is None:
                return None
            bound[parameter.name] = text
        return bound

    def instance(self, name, given):
        """The name of the structure for ``name<given...>``, or ``None``."""
        if name in self.alias_templates:
            alias = self.alias_templates[name]
            bound = self.arguments(alias, given)
            return (
                None
                if bound is None
                else self.resolve(
                    self.owner.replace_words(str(alias.alias_type), bound)
                )
            )
        template = self.templates[name]
        bound = self.arguments(template, given)
        if bound is None:
            return None
        values = list(bound.values())
        key = (name, tuple(map(self.owner.canonical, values)))
        if key in self.made:
            return self.made[key]
        if len(self.made) >= _MAX_INSTANCES:
            return None
        chosen = self.definition(template, name, values, bound)
        if chosen is None:
            return None
        source, bound = chosen
        spelled = re.sub(r"\W+", "_", "_".join([name, *values])).strip("_")
        if spelled in self.owner.taken:
            spelled = unused_identifier_name(spelled, self.owner.taken)
        self.owner.taken.add(spelled)
        self.made[key], self.origins[spelled] = spelled, (name, values)
        clone = copy.deepcopy(source)
        clone.name, clone.template_parameters = name, None
        clone.is_record_template = False
        self.owner.keep_value_types(clone, source, bound)
        injected = re.compile(rf"(?<![\w.]){re.escape(name)}\b(?!\s*<)")
        # The class template's own name stands for the structure inside it ([temp.local]).
        rewrite_text(
            clone,
            lambda text: injected.sub(
                spelled, self.resolve(self.owner.replace_words(text, bound))
            ),
        )
        clone.name = spelled
        for function in _member_templates(clone):
            rewrite_text(
                function,
                lambda text: injected.sub(
                    spelled, self.owner.replace_words(text, bound)
                ),
            )
        write_type_calls(clone)
        self.declare_types(clone)
        self.answer_traits(clone)
        self.keep_branches(clone)
        self.instances.append(clone)
        self.owner.added(clone)
        return spelled

    def answer_traits(self, struct):
        """Write what the traits in the types and values of the data members of ``struct`` say."""
        members = [
            member
            for member in struct.members or []
            if not isinstance(member, FunctionNode) and _asks(member)
        ]
        if members:
            constants = member_scope(self.declaration_constants, struct)
            with self.owner.constant_scope(constants):
                for member in members:
                    fold_traits(member, self.owner.canonical, constants)

    def keep_branches(self, struct):
        """Drop the branches that the member functions of the instance ``struct`` discard."""
        templates = {id(function) for function in _member_templates(struct)}
        members = None
        for function in list(walk(struct)):
            if (
                not isinstance(function, FunctionNode)
                or id(function) in templates
                or not has_constexpr_branches(function)
            ):
                continue
            members = members or member_scope(self.declaration_constants, struct)
            members.push()
            with self.owner.constant_scope(members):
                self.owner.declare_locals(function)
                resolve = self.owner.types.named_in(function)
                fold_traits(function, self.owner.canonical, members, resolve)
                keep_chosen_branches(function, members)
            members.pop()

    def definition(self, template, name, values, bound):
        """The definition that ``name<values...>`` takes and the values of its own parameters."""
        partial = []
        for item in self.special.get(name, ()):
            patterns = _split_name(item.name)[1]
            matched = self.match(item, patterns, values)
            if matched is None:
                continue
            if not template_parameters(item):
                return item, {}
            partial.append((item, matched))
        if len(partial) > 1:
            return None
        if partial:
            return partial[0]
        return (
            (template, bound) if template.members or self.has_body(template) else None
        )

    @staticmethod
    def has_body(template):
        return getattr(template, "has_body", True) and hasattr(template, "base_classes")

    def match(self, item, patterns, values):
        """The parameters of the specialization ``item`` for ``values``, or ``None`` when it does not match."""
        if len(patterns) != len(values):
            return None
        names = {parameter.name for parameter in template_parameters(item) or []}
        bound = {}
        for pattern, value in zip(patterns, values):
            base, levels = strip_declarator(pattern)
            if base in names:
                for _level in range(levels):
                    if not value.endswith("*"):
                        return None
                    value = value[:-1].rstrip()
                known = bound.setdefault(base, value)
                if self.owner.canonical(known) != self.owner.canonical(value):
                    return None
            elif names & set(re.findall(r"\w+", pattern)):
                inner, own = _split_name(pattern)
                origin = self.origins.get(value)
                if origin is None or origin[0] != inner:
                    return None
                nested = self.match(item, own, origin[1])
                if nested is None or any(
                    bound.setdefault(key, text) != text for key, text in nested.items()
                ):
                    return None
            else:
                constants = (
                    self.declaration_constants
                    if isinstance(item, FunctionNode)
                    else self.owner.constants
                )
                folded = fold_integer_constant(pattern, constants)
                text = self.resolve(pattern) if folded is None else str(folded[0])
                if self.owner.canonical(text) != self.owner.canonical(
                    value.rstrip("uU") if folded is not None else value
                ) and {text, value} not in ({"0", "false"}, {"1", "true"}):
                    return None
        return bound

    def deduce(self, function, declared, given):
        """The parameters in ``const Vec<T, N>&`` for an argument of type ``Vec_float_3``.

        ``None`` when ``declared`` names no class template, ``False`` when the argument is not made from it.
        """
        pattern, levels = strip_declarator(str(declared))
        name, patterns = _split_name(pattern)
        if name not in self.templates or "<" not in pattern:
            return None
        if re.search(r">\s*::", pattern):
            # Nothing is deduced from ``typename Vec<T>::Type`` (C++17 [temp.deduct.type]p5).
            return []
        text, own = strip_declarator(str(given or ""))
        text = self.owner.canonical(text)
        origin = self.origins.get(text)
        if origin is None or origin[0] != name or own != levels:
            return False
        # A fixed argument is a constraint, not a parameter to deduce.
        # Tile<16, T> and Tile<32, T> cannot both accept Tile<16, int>.
        if len(patterns) < len(origin[1]):
            parameters = template_parameters(self.templates[name])
            for parameter in parameters[len(patterns) :]:
                if parameter.default is None:
                    return False
                substitutions = {
                    part.name: text for part, text in zip(parameters, patterns)
                }
                patterns.append(
                    self.owner.replace_words(parameter.default, substitutions)
                )
        matched = self.match(function, patterns, origin[1])
        return False if matched is None else list(matched.items())

    # The program -------------------------------------------------------------------------------------------------
    def drop_templates(self, dependencies):
        """Take out the templates, except one that no parameter changes or that something generic still names."""
        named, alone = set(), True
        for items in (*self.lists, *self.functions):
            for item in items:
                if not self.is_template(item):
                    named |= dependencies(item)
                    alone = alone and not isinstance(item, (StructNode, FunctionNode))
        if alone:
            # A header of templates alone: nothing here says which ones a program makes.
            return
        for items in self.lists:
            kept = []
            for item in items:
                if self.is_template(item):
                    base = _split_name(item.name)[0]
                    made = any(origin[0] == base for origin in self.origins.values())
                    names = {part.name for part in template_parameters(item) or []}
                    body = [
                        part
                        for field in ("members", "methods", "static_methods")
                        for part in getattr(item, field, None) or []
                    ] or [str(getattr(item, "alias_type", ""))]
                    if made or (base not in named and names & _words(body)):
                        continue
                kept.append(item)
            items[:] = kept

    @staticmethod
    def is_template(item):
        return is_record_template(item) or (
            isinstance(item, TypeAliasNode) and bool(template_parameters(item))
        )

    def drop_unused_names(self, waiting, words, dependencies):
        """Drop the aliases that nothing uses, and the structures that only they name.

        C++ makes no structure for ``using D = Complex<double>;`` alone, and a target may have no ``double``.
        """
        aliases, used, pending = {}, set(), []
        for items in self.lists:
            for item in items:
                if isinstance(item, TypeAliasNode):
                    aliases[str(item.name)] = _words(str(item.alias_type).split())
                elif not is_record_template(item):
                    pending.append(dependencies(item))
        for functions in self.functions:
            pending += [dependencies(item) for item in functions]
        while pending:
            for name in pending.pop() - used:
                used.add(name)
                pending += [table[name] for table in (aliases, words) if name in table]
        for name in waiting.keys() - used:
            del waiting[name]
        for items in self.lists:
            items[:] = [
                item
                for item in items
                if not isinstance(item, TypeAliasNode)
                or str(item.name) in used
                or aliases[str(item.name)].isdisjoint(words)
            ]

    def place(self):
        """Put each structure before its first use and take the class templates out of the program."""
        if self.pattern is None:
            return
        # Placement only prunes and orders fully rewritten declarations.
        # Keep each one and its dependencies for this operation alone.
        uses = {}

        def dependencies(item):
            key = id(item)
            if key not in uses:
                uses[key] = item, _words(item)
            return uses[key][1]

        self.drop_templates(dependencies)
        waiting = {str(item.name): item for item in self.instances}
        words = {name: dependencies(item) for name, item in waiting.items()}
        self.drop_unused_names(waiting, words, dependencies)
        for items in self.lists:
            if not any(isinstance(item, (StructNode, FunctionNode)) for item in items):
                continue
            result = []

            def emit(item, used, result=result):
                for name in sorted(used & waiting.keys()):
                    if name in waiting:
                        emit(waiting.pop(name), words[name])
                result.append(item)

            for item in items:
                emit(item, dependencies(item) if waiting else set())
            for name in list(waiting):
                if name in waiting:
                    emit(waiting.pop(name), words[name])
            items[:] = result
        if waiting and self.lists:
            # A program whose only structures are templates.
            self.lists[0].extend(waiting.values())
