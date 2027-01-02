"""Measure files that are too large for the time limit by a fixed sample of their kernels.

MLX's ``binary.metal`` holds a kernel for each pair of an operation and a type. Translated whole it passes the time
limit, and that says nothing about its kernels, which a project translates one at a time. A unit of the manifest
names the targets where that is so, with a number of kernels: ``"kernelSamples": {"hlsl": 8}``. Its cell translates
that many kernels, each to its own artifact, and the checker must accept them all.

The sample is spread evenly over the file, so that it holds different templates, and is the same in each run. A cell
that passes is ``sampled`` and never ``usable``, since most of the kernels were not translated.
"""

from __future__ import annotations


def spread(names, count):
    """``count`` of ``names``: the first one, the last one and others at even distances between them."""
    if len(names) <= count:
        return list(names)
    if count == 1:
        return [names[0]]
    last = len(names) - 1
    return [names[round(index * last / (count - 1))] for index in range(count)]


def translate_sample(
    source, backend, count, format_output=False, max_workers=1, **options
):
    """Translate ``count`` kernels of ``source``: their artifacts and the number of kernels the file holds."""
    from crosstl import translate_entries
    from crosstl.translation_artifacts import (
        TranslationArtifact,
        discovered_repeated_stage_entries,
    )

    # A file with kernels to choose from is one that GLSL, with its one entry for each stage, cannot hold whole.
    found = discovered_repeated_stage_entries(source, "opengl", **options)
    if not found:
        raise ValueError(f"No kernels to choose a sample from in {source}")
    stages = {name: stage for stage, name in found}
    names = spread(list(stages), count)
    artifacts = translate_entries(
        source,
        backend,
        names,
        format_output=format_output,
        max_workers=max_workers,
        **options,
    )
    if artifacts.keys() != set(names):
        raise ValueError(
            f"Translation did not return exactly the selected kernels of {source}"
        )
    return (
        tuple(
            TranslationArtifact(code, name, stages[name])
            for name, code in artifacts.items()
        ),
        len(stages),
    )
