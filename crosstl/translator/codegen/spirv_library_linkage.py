"""Linkage of a SPIR-V module that holds functions but no entry point.

A shader library, such as the ``[[stitchable]]`` functions of an app or a file of helpers, has no stage. SPIR-V allows
a module without ``OpEntryPoint`` only with the ``Linkage`` capability (SPIR-V 1.6, section 2.16.1), and another module
finds a function of it by the name in its ``LinkageAttributes`` decoration.
"""

import re
from collections import Counter

__all__ = ["external_function_names", "library_function_exports"]


# Functions that the translator adds. Two modules may both hold one, and a linker takes an exported name once.
_ADDED = re.compile(r"_*(?:cgl|crosstl|crossgl)_")


def external_function_names(program):
    """The functions of ``program`` that another module may call: its own definitions but the ``static`` ones."""
    functions = [
        function
        for function in getattr(program, "functions", None) or []
        if getattr(function, "body", None) is not None
    ]
    internal = {
        function.name
        for function in functions
        if getattr(function, "linkage", None) == "internal"
    }
    return list(
        dict.fromkeys(
            function.name
            for function in functions
            if function.name not in internal and not _ADDED.match(function.name)
        )
    )


def library_function_exports(names, overloads):
    """``OpDecorate`` lines that export the functions called ``names``.

    ``overloads`` gives the definitions of each name with their signatures. Overloads share a name, and a linkage name
    knows no types, so the parameter types of an overload follow its name: ``shade(v3float;float;``.
    """
    lines = []
    for name in names:
        definitions = {
            definition.id: signature
            for definition, signature in overloads.get(name, ())
        }
        spellings = {
            identifier: (
                name
                if len(definitions) == 1
                else f"{name}({''.join(f'{parameter.type.base_type};' for parameter in parameters)}"
            )
            for identifier, (_, parameters) in definitions.items()
        }
        taken = Counter(spellings.values())
        lines.extend(
            f'OpDecorate %{identifier} LinkageAttributes "{spelling}" Export'
            for identifier, spelling in spellings.items()
            if taken[spelling] == 1
        )
    return lines
