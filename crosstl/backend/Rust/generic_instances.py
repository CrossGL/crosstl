"""Instances of generic Rust functions.

Rust compiles a generic function once for each set of type and constant arguments it is called with
(The Rust Reference, "Generic parameters"). The importer writes the same instances: ``twice(1.5f32)`` calls
``twice_float``, whose body is ``twice``'s with ``f32`` for ``T``, and ``total([1.0, 2.0])`` of a
``fn total<const N: usize>`` calls ``total_2``. The arguments are those the call names, ``twice::<f32>``, or the ones
its values give.

A generic function whose arguments a call does not determine is written as CrossGL's ``generic<T, N>`` function, which
the targets instantiate where they can. So is one that a library, a crate without an entry point, does not call.
"""

from __future__ import annotations

import copy
import re

from .RustAst import ASTNode

__all__ = ["RustGenericInstanceMixin", "generic_parameter_names"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_SCALARS = {
    "float": "f32",
    "double": "f64",
    "half": "f16",
    "int": "i32",
    "uint": "u32",
}
_GLAM = re.compile(r"(?:([biud]?)vec([234])|mat([234])(?:x\3)?)")


def generic_parameter_names(generics):
    """The names of the type and constant parameters in ``generics``, without the lifetimes."""
    names = []
    for generic in generics or []:
        parameter = re.match(r"(?:const\s+)?([A-Za-z_]\w*)", str(generic).strip())
        if parameter is not None:
            names.append(parameter.group(1))
    return names


def _rust_spelling(type_name):
    """The Rust name of a type the importer may have mapped already, for paths such as ``T::ZERO``."""
    if type_name in _SCALARS:
        return _SCALARS[type_name]
    glam = _GLAM.fullmatch(type_name)
    if glam is None:
        return type_name
    prefix, size, matrix = glam.groups()
    return f"Mat{matrix}" if matrix else f"{(prefix or '').upper()}Vec{size}"


def _substitute(value, replacements):
    """``value`` with the generic names of ``replacements`` replaced in every name, type and path below it."""
    if isinstance(value, str):
        names = "|".join(map(re.escape, replacements))
        return re.sub(
            rf"\b(?:{names})\b", lambda name: replacements[name.group(0)], value
        )
    if isinstance(value, list):
        return [_substitute(element, replacements) for element in value]
    if isinstance(value, tuple):
        return tuple(_substitute(element, replacements) for element in value)
    if isinstance(value, ASTNode):
        for attribute, child in list(vars(value).items()):
            setattr(value, attribute, _substitute(child, replacements))
    return value


class RustGenericInstanceMixin:
    """Names and writes the instances of generic functions."""

    def start_generic_instances(self):
        self.generic_instance_names = {}
        self.generic_instance_queue = []
        self.generic_templates = set()
        self.template_parameter_names = set()

    def generic_parameter_list(self, generics):
        """``generic<T, N> `` for the parameters of ``generics``, ``""`` when there are none.

        CrossGL checks an instance, not the parameter, so the trait bounds of ``T`` have no counterpart.
        """
        names = generic_parameter_names(generics)
        return f"generic<{', '.join(names)}> " if names else ""

    def call_function_name(self, node):
        """The CrossGL name of the function the call ``node`` calls."""
        instance = self.generic_instance_name(node)
        return instance if instance is not None else self.map_function(node.name)

    def generic_instance_name(self, node):
        """The instance of a generic function of the crate that ``node`` calls, else ``None``."""
        if not isinstance(node.name, str):
            return None
        function_name, explicit = self.split_function_type_arguments(node.name)
        if self.lookup_local_callable_name(function_name) is not None:
            return None
        signature = self.lookup_user_function_signature(function_name)
        if signature is None:
            return None
        resolved = self.resolve_imported_module_path(function_name)
        function = self.function_definitions.get(resolved)
        if function is None:
            resolved = self.current_module_user_function_name(resolved)
            function = self.function_definitions.get(resolved)
        names = generic_parameter_names(getattr(function, "generics", None))
        if not names:
            return None
        substitutions = self.generic_call_substitutions(signature, node.args, explicit)
        arguments = [substitutions.get(name) for name in names]
        if not all(arguments) or any(
            word in self.template_parameter_names
            for argument in arguments
            for word in _WORD.findall(argument)
        ):
            self.generic_templates.add(resolved)
            return None
        key = (resolved, tuple(str(self.map_type(argument)) for argument in arguments))
        instance = self.generic_instance_names.get(key)
        if instance is None:
            suffix = "_".join(re.sub(r"\W+", "_", part).strip("_") for part in key[1])
            instance = self.crossgl_identifier(
                f"{resolved.replace('::', '_')}_{suffix}", self.user_function_names
            )
            self.user_function_names.add(instance)
            self.generic_instance_names[key] = instance
            self.function_type_signatures[instance] = {
                "return_type": self.apply_type_substitutions(
                    signature["return_type"], substitutions
                ),
                "params": [],
                "generic_names": [],
            }
            self.generic_instance_queue.append(
                (function, instance, dict(zip(names, arguments)))
            )
        return instance

    def generate_generic_functions(self, functions, has_entry_points):
        """The instances of the generic ``functions``, and the functions a call does not determine.

        A crate with entry points is complete, so a generic function that nothing in it calls has no code, as in rustc.
        """
        code = ""
        written = set()
        while True:
            if self.generic_instance_queue:
                function, name, arguments = self.generic_instance_queue.pop(0)
                instance = _substitute(
                    copy.deepcopy(function),
                    {key: _rust_spelling(value) for key, value in arguments.items()},
                )
                instance.name = name
                instance.generics = []
                code += self.generate_function(instance, indent=1)
                continue
            instantiated = {name for name, _arguments in self.generic_instance_names}
            function = next(
                (
                    function
                    for function in functions
                    if function.name not in written
                    and (
                        function.name in self.generic_templates
                        or not (has_entry_points or function.name in instantiated)
                    )
                ),
                None,
            )
            if function is None:
                return code
            written.add(function.name)
            code += self.generate_generic_template(function)

    def generate_generic_template(self, function):
        self.template_parameter_names = set(generic_parameter_names(function.generics))
        try:
            return self.generate_function(function, indent=1)
        finally:
            self.template_parameter_names = set()
