"""Every artifact of one translation, with the source imported once.

A GLSL compilation unit holds one entry point per stage, ``main`` (GLSL 4.60 and GLSL ES 3.20 section 6.1), so the
GLSL generators refuse a whole program with two entries of one stage
(:mod:`crosstl.translator.codegen.glsl_stage_entries`), and such a source is translated one entry per artifact with
:func:`crosstl.translate_entries`. Translating the whole file first only to learn from that refusal which entries it
holds imports the source twice: the front end, the Metal template materialization and the rule-carrying passes run
once for the refused whole program and again for its entries, and for a large source they cost most of the
translation.

:func:`translate_artifacts` decides before importing. When the target holds one entry per stage and the source's
entry discovery (the same discovery the project pipeline splits units by, :mod:`crosstl.project.glsl_entry_split`)
finds two entries of one stage, it translates the discovered entries with one import. Otherwise it translates the
whole file, and still splits it on the generator's refusal when discovery could not see the entries.
CUDA, HIP and OpenCL C kernel macros can produce many entries. For GLSL, select those kernels from
the imported program before lowering it. Each artifact
is exactly what :func:`crosstl.translate` returns for the whole file or for that ``entry_point``.
"""

from __future__ import annotations

import copy
import functools
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .entry_workers import Retry, check_workers, parallel_entries
from .translator.codegen.registry import BACKEND_REGISTRY, normalize_backend_name
from .translator.entry_discovery import ENTRY_DISCOVERY_AVAILABLE
from .translator.source_registry import SOURCE_REGISTRY, register_default_sources
from .translator.stage_feasibility import refuse_infeasible_entry_stages
from .translator.stage_utils import normalize_stage_name

__all__ = ["TranslationArtifact", "holds_one_entry_per_stage", "translate_artifacts"]

# Why a discovered entry could not be selected: discovery and the imported program disagree about its name, and the
# whole-file translation is the one that reports the program's own entries.
_UNSELECTABLE_ENTRY_REASONS = frozenset({"not-found", "ambiguous"})


@dataclass(frozen=True)
class TranslationArtifact:
    """One generated artifact: the whole file (``entry_point`` is ``None``) or one entry of ``stage``."""

    code: str
    entry_point: str | None = None
    stage: str | None = None


def holds_one_entry_per_stage(target: str) -> bool:
    """Whether ``target``'s generator refuses a program with two entries of one stage."""
    spec = BACKEND_REGISTRY.get(normalize_backend_name(target) or target)
    return spec is not None and bool(
        getattr(spec.codegen_class, "one_entry_per_stage", False)
    )


def translate_artifacts(
    file_path: str,
    backend: str,
    format_output: bool = True,
    source_backend: str | None = None,
    *,
    include_paths: Sequence[str] | None = None,
    defines: Mapping[str, str] | None = None,
    source_options: Mapping[str, Any] | None = None,
    max_workers: int = 1,
) -> tuple[TranslationArtifact, ...]:
    """Translate ``file_path`` to ``backend`` as the artifacts the target needs, importing the source once.

    Returns one whole-file artifact, or one artifact per entry, in source order, when the target's compilation unit
    holds one entry per stage and the source has two entries of a stage. A refusal of the whole file, or of any
    entry, is raised as :func:`crosstl.translate` raises it. With ``max_workers`` above one, independent GLSL entries
    can be generated in separate processes. Call from an importable main module with a main guard.
    """
    from . import _crosstl

    check_workers(max_workers)
    options = {
        "include_paths": include_paths,
        "defines": defines,
        "source_options": source_options,
    }
    stage_entries = discovered_repeated_stage_entries(
        file_path, backend, source_backend, **options
    )
    if stage_entries:
        try:
            return _entry_artifacts(
                file_path,
                backend,
                stage_entries,
                format_output,
                source_backend,
                options,
                max_workers,
            )
        except ValueError as error:
            if getattr(error, "reason", None) not in _UNSELECTABLE_ENTRY_REASONS:
                raise
    try:
        if not stage_entries and _kernel_source(file_path, backend, source_backend):
            artifacts, entries = render_entries(
                file_path,
                backend,
                source_backend,
                None,
                format_output,
                max_workers=max_workers,
                **options,
            )
            if entries:
                return tuple(
                    TranslationArtifact(artifacts[name], entry_point=name, stage=stage)
                    for stage, name in entries
                )
            return (TranslationArtifact(artifacts[None]),)
        code = _crosstl.translate(
            file_path,
            backend=backend,
            format_output=format_output,
            source_backend=source_backend,
            **options,
        )
    except Exception as error:
        stage_entries = tuple(getattr(error, "stage_entries", None) or ())
        if not stage_entries:
            raise
        return _entry_artifacts(
            file_path,
            backend,
            stage_entries,
            format_output,
            source_backend,
            options,
            max_workers,
        )
    return (TranslationArtifact(code),)


def discovered_repeated_stage_entries(
    file_path: str,
    backend: str,
    source_backend: str | None = None,
    *,
    include_paths: Sequence[str] | None = None,
    defines: Mapping[str, str] | None = None,
    source_options: Mapping[str, Any] | None = None,
) -> tuple[tuple[str, str], ...]:
    """The ``(stage, entry)`` pairs to translate one per artifact, or ``()`` to translate the whole file.

    They are the source's discovered entries when ``backend`` holds one entry per stage and two of them share a
    stage. A source whose entries no stage of ``backend`` supports raises the whole file's stage refusal first, as
    :func:`crosstl.translate` does before importing it.
    """
    from ._crosstl import _read_shader_source

    target = normalize_backend_name((backend or "").strip().lower())
    if not target or not holds_one_entry_per_stage(target):
        return ()
    register_default_sources()
    spec = (
        SOURCE_REGISTRY.get(source_backend)
        if source_backend
        else SOURCE_REGISTRY.get_by_extension(str(file_path))
    )
    if spec is None or getattr(spec, "entry_point_discoverer", None) is None:
        return ()
    code = _read_shader_source(str(file_path), spec.name)
    try:
        discovery = spec.discover_entry_points(
            code,
            str(file_path),
            include_paths=include_paths,
            defines=defines,
            source_options=source_options,
        )
    except Exception:  # noqa: BLE001
        # The whole-file translation reports the source's own error.
        return ()
    if discovery.status != ENTRY_DISCOVERY_AVAILABLE:
        return ()
    stage_entries = tuple(
        (normalize_stage_name(entry.stage), entry.name) for entry in discovery.entries
    )
    names = [name for _stage, name in stage_entries]
    # An entry is selected by name, so a name discovery gives two entries leaves the choice to the generator.
    if any(stage is None or not name for stage, name in stage_entries) or len(
        set(names)
    ) != len(names):
        return ()
    if max(Counter(stage for stage, _ in stage_entries).values(), default=0) < 2:
        return ()
    refuse_infeasible_entry_stages(
        spec,
        code,
        target,
        file_path=str(file_path),
        include_paths=include_paths,
        defines=defines,
        source_options=source_options,
    )
    return stage_entries


def _entry_artifacts(
    file_path,
    backend,
    stage_entries,
    format_output,
    source_backend,
    options,
    max_workers,
):
    from ._crosstl import translate_entries

    names = [name for _stage, name in stage_entries]
    artifacts = translate_entries(
        file_path,
        backend,
        names,
        format_output,
        source_backend,
        max_workers=max_workers,
        **options,
    )
    return tuple(
        TranslationArtifact(artifacts[name], entry_point=name, stage=stage)
        for stage, name in stage_entries
    )


def _kernel_source(file_path, backend, source_backend):
    """The C-family kernel importers that split GLSL by compute entry after macro expansion."""
    if normalize_backend_name((backend or "").strip().lower()) != "opengl":
        return False
    register_default_sources()
    spec = (
        SOURCE_REGISTRY.get(source_backend)
        if source_backend
        else SOURCE_REGISTRY.get_by_extension(str(file_path))
    )
    return spec is not None and spec.name in {"cuda", "hip", "opencl"}


def imported_kernel_entries(program):
    """Use the same source order as the generator's repeated-stage diagnostic."""
    from .translator.codegen.glsl_stage_entries import GLSL_STAGE_ENTRY_TYPES
    from .translator.codegen.stage_utils import collect_stage_entry_records

    records = collect_stage_entry_records(program, None, GLSL_STAGE_ENTRY_TYPES)
    entries = tuple((stage, function.name) for _, stage, function in records)
    if len(entries) < 2 or any(
        stage != "compute" or not name for stage, name in entries
    ):
        return ()
    if len({name for _, name in entries}) != len(entries):
        return ()
    return entries


def render_entries(
    file_path,
    backend,
    source_backend,
    names,
    format_output,
    *,
    include_paths,
    defines,
    source_options,
    narrow_buffer_layout="widened",
    index_ranges="assumed",
    max_workers=1,
):
    """Import once for selected entries, or discover the kernels during import if names is None.

    Some passes follow pointers through the whole program and change nothing where one kernel has a pointer that they
    cannot follow. So a kernel that is refused beside others is translated once more alone, as its artifact must be
    the one that :func:`crosstl.translate` returns for this entry point.
    """
    from . import _crosstl
    from .translator.codegen import get_codegen
    from .translator.codegen.index_range_contracts import check_index_ranges
    from .translator.semantics.word_view_fallback import (
        WordViewRetry,
        generate_or_view_words,
        import_or_view_words,
    )

    check_workers(max_workers)
    # Keep the snapshot in the parent and out of the serialized worker input.
    # Discovery and single-entry retries still do their own complete import.
    retry = WordViewRetry() if names and len(names) > 1 else None
    import_target = functools.lru_cache(maxsize=None)(
        lambda word_views=False: _crosstl._target_program(
            file_path,
            backend,
            source_backend,
            include_paths=include_paths,
            defines=defines,
            source_options=source_options,
            entry_point=names[0] if names else None,
            entry_points=names,
            split_kernels=names is None,
            narrow_buffer_layout=narrow_buffer_layout,
            word_views=word_views,
            word_retry=retry,
        )
    )

    def alone(name):
        artifacts, _entries = render_entries(
            file_path,
            backend,
            source_backend,
            [name],
            format_output,
            include_paths=include_paths,
            defines=defines,
            source_options=source_options,
            narrow_buffer_layout=narrow_buffer_layout,
            index_ranges=index_ranges,
        )
        return artifacts[name]

    try:
        target = import_or_view_words(import_target)
    except ValueError:
        if names is None or len(names) < 2:
            raise
        return {name: alone(name) for name in names}, ()
    generator = get_codegen(target.requested_backend)
    copies = callable(getattr(generator, "entry_scoped_ast", None))
    check_index_ranges(index_ranges)
    target.index_ranges = index_ranges
    selected = (
        names
        if names is not None
        else [name for _, name in target.kernel_entries] or [None]
    )

    if target.normalized_backend in {"opengl", "directx"} and len(selected) > 1:
        from .translator.codegen.compute_entries import compute_entries

        target.compute_entries = compute_entries(generator, target.program)

    def generate_entry(name):
        def generate(program):
            # A generator legalizes the program it is given in place; entry_scoped_ast returns a copy instead.
            program = program if copies else copy.deepcopy(program)
            return _crosstl._generate_for_target(target, name, program)

        code, _codegen = generate_or_view_words(
            target.program, generate, lambda: import_target(True).program
        )
        return code

    batch = parallel_entries(generator, target, selected, max_workers)

    # A word-backed import has its own helpers and stage declarations.
    # Share it between all the pointer retries just like the typed import.
    retries = [name for name, code in batch.items() if code is Retry.WORD_VIEWS]
    if retries:
        try:
            words = import_target(True)
            words.index_ranges = index_ranges
            words.compute_entries = compute_entries(generator, words.program)
            if len(retries) == 1:
                name = retries[0]
                batch[name] = _crosstl._generate_for_target(words, name)[0]
            else:
                batch.update(parallel_entries(generator, words, retries, max_workers))
        except ValueError:
            # An unsuccessful word import or single retry needs the
            # original diagnostic. Reproduce it in source order below.
            pass

    def render(name):
        try:
            code = batch.get(name)
            return _crosstl._finish_output(
                code if isinstance(code, str) else generate_entry(name),
                target.normalized_backend,
                format_output,
                None,
            )
        except ValueError as error:
            if len(selected) < 2:
                raise
            refusal = error
        try:
            return alone(name)
        except ValueError:
            if names is None:
                raise refusal from None
            raise

    artifacts = {name: render(name) for name in selected}
    return artifacts, target.kernel_entries
