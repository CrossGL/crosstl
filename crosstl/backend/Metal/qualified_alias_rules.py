"""The rewrites of ``Owner::alias`` that the concrete structs of a Metal source define."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

__all__ = ["QualifiedAliasRules"]


def _type_pattern(type_text):
    """A pattern for ``type_text`` with any white space around its punctuation."""
    return "".join(
        (
            r"\s*"
            if not part or part.isspace()
            else (
                rf"\s*{re.escape(part)}\s*"
                if part in {"::", "<", ">", ",", "*", "&"}
                else re.escape(part)
            )
        )
        for part in re.split(r"(\s+|::|[<>,*&])", type_text)
    )


@lru_cache(maxsize=8192)
def _rule_pattern(owner, alias):
    """The pattern of ``owner::alias``. Every pass over a source asks for the same ones, so they are kept."""
    return re.compile(
        rf"(?<![A-Za-z0-9_:])(?:typename\s+)?(?:::)?{owner}\s*::\s*{re.escape(alias)}\b"
    )


class QualifiedAliasRules:
    """The rules of one list of structs, for any number of texts.

    Every rule rewrites ``Owner::alias``, so a rule can match only text that spells its alias. Rules are built in a
    fixed order as their aliases appear in a text; each owner's patterns and each alias's target are resolved at most
    once. An instance is valid while the structs and the materialized specializations do not change.
    """

    def __init__(self, preprocessor, structs):
        self.preprocessor = preprocessor
        self.structs_by_name = {struct.name: struct for struct in structs}
        self.owner_name_counts = Counter(struct.name for struct in structs)
        self.candidates = [
            (struct, alias)
            for struct in structs
            for alias in struct.type_aliases
            if alias not in struct.type_alias_templates
        ]
        self._owners_by_struct = {}
        self._rules_by_candidate = {}
        self._owner_names = {}

    def matching(self, text):
        """The ``(pattern, target)`` rules whose alias ``text`` spells."""
        return [
            rule
            for index, (_struct, alias) in enumerate(self.candidates)
            if alias in text and self._names_an_owner(index, text)
            for rule in self._candidate_rules(index)
        ]

    def _candidate_rules(self, index):
        rules = self._rules_by_candidate.get(index)
        if rules is not None:
            return rules
        struct, alias = self.candidates[index]
        target = self.preprocessor._canonicalize_struct_scoped_type(
            alias, struct, self.structs_by_name
        )
        owners = self._owner_patterns(struct) if target and target != alias else ()
        rules = self._rules_by_candidate[index] = [
            (_rule_pattern(owner, alias), target) for owner in owners
        ]
        return rules

    def _names_an_owner(self, index, text):
        """Whether ``text`` spells the first name of one of the owners, which every match starts with."""
        names = self._owner_names.get(index)
        if names is None:
            struct, _alias = self.candidates[index]
            names = self._owner_names[index] = {
                re.match(r"\w*", spelling.lstrip()).group()
                for spelling in self._owner_spellings(struct)
            }
        return any(name in text for name in names)

    def _owner_patterns(self, struct):
        owners = self._owners_by_struct.get(id(struct))
        if owners is None:
            owners = self._owners_by_struct[id(struct)] = sorted(
                {_type_pattern(spelling) for spelling in self._owner_spellings(struct)}
            )
        return owners

    def _owner_spellings(self, struct):
        spellings = {struct.qualified_name} if struct.qualified_name else set()
        if self.owner_name_counts[struct.name] == 1:
            spellings.add(struct.name)
        specialization = self.preprocessor._materialized_struct_specializations.get(
            struct.name
        )
        if specialization is not None:
            source_name, source_arguments = specialization
            spellings.add(f"{source_name}<{', '.join(source_arguments)}>")
        return spellings
