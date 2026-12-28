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


def check(source: str) -> None:
    """Parse and check CrossGL source text without generating a shader.

    Return None on success. Semantic errors raise a typed diagnostic with
    the same project_diagnostic_code used by translation. Target-specific
    capability checks still run when translating to the chosen backend.
    """
    from .translator.semantics import check_crossgl_program
    from .translator.source_registry import SOURCE_REGISTRY, register_default_sources

    if not isinstance(source, str):
        raise TypeError("CrossGL source must be text")
    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(source)
    check_crossgl_program(program)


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
