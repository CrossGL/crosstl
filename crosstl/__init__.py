"""Public package interface for CrossGL Translator."""

from importlib import import_module

__all__ = [
    "check",
    "translate",
    "translate_with_metadata",
    "translate_entries",
    "translate_artifacts",
    "TranslationArtifact",
    "TranslationResult",
    "supported_backends",
    "supported_sources",
    "project",
]


def check(source: str, *, backend: str = "cgl") -> None:
    """Parse and check CrossGL source text without generating a shader.

    Pass a backend name or alias to check declarations in that target's
    context, including built-ins specific to the target. Return None on
    success. Semantic errors raise a typed diagnostic with the same
    project_diagnostic_code used by translation. Device capabilities and
    generated code still require translation and validation.
    """
    from .translator.semantics import check_crossgl_program
    from .translator.source_registry import SOURCE_REGISTRY, register_default_sources

    if not isinstance(source, str):
        raise TypeError("CrossGL source must be text")
    if not isinstance(backend, str):
        raise TypeError("CrossGL check backend must be text")
    target = "cgl"
    if backend.strip().lower() not in {"cgl", "crossgl"}:
        from .translator.codegen import normalize_backend_name
        from .translator.plugin_loader import discover_backend_plugins

        discover_backend_plugins()
        target = normalize_backend_name(backend)
        if not target:
            raise ValueError(f"Unsupported backend '{backend}'")
    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(source)
    check_crossgl_program(program, target=target)


def supported_backends():
    """Return registered target backend names."""
    from .translator import supported_backends as _supported_backends

    return _supported_backends()


def supported_sources():
    """Return registered source backend names."""
    from .translator import supported_sources as _supported_sources

    return _supported_sources()


def __getattr__(name):
    if name == "translate":
        from ._crosstl import translate

        return translate
    if name in {"translate_with_metadata", "translate_entries", "TranslationResult"}:
        from . import _crosstl

        return getattr(_crosstl, name)
    if name in {"translate_artifacts", "TranslationArtifact"}:
        from . import translation_artifacts

        return getattr(translation_artifacts, name)
    if name == "project":
        return import_module(f"{__name__}.project")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
