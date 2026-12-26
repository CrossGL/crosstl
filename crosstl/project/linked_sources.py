"""The files that a project's source option ``linked_sources`` names, whose functions its units call."""

from __future__ import annotations

import glob
import hashlib
from pathlib import Path

from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from crosstl.translator.semantics.linked_programs import (
    LINKED_SOURCES_OPTION,
    split_linked_sources,
)

__all__ = [
    "LinkedSourceMissingError",
    "linked_source_hashes",
    "resolved_linked_sources",
]


class LinkedSourceMissingError(TranslationDiagnostic):
    """A pattern of ``linked_sources`` that matches no file."""

    def __init__(self, pattern):
        super().__init__(
            f"the source option 'linked_sources' names '{pattern}', which matches no file of the project",
            code=f"{CODE_PREFIX}linked-source-missing",
        )


def resolved_linked_sources(root, source_options, unit_path=None) -> list:
    """The absolute paths that ``linked_sources`` names: files or patterns (``Shaders/**/*.metal``) under ``root``.

    ``unit_path``, the file they are linked with, is left out.
    """
    paths = {}
    for pattern in split_linked_sources(source_options)[0]:
        matches = sorted(
            path
            for path in glob.glob(str(Path(root) / pattern), recursive=True)
            if Path(path).is_file()
        )
        if not matches:
            raise LinkedSourceMissingError(pattern)
        paths.update(dict.fromkeys(matches))
    return [path for path in paths if unit_path is None or Path(path) != unit_path]


def linked_source_hashes(root, options_of_units) -> dict:
    """The content hash of each file that the options in ``options_of_units`` link, by its path."""
    paths = set()
    for options in options_of_units:
        if options.get(LINKED_SOURCES_OPTION):
            try:
                paths.update(resolved_linked_sources(root, options))
            except LinkedSourceMissingError:
                continue  # The unit's own translation reports the pattern.
    return {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in sorted(paths)
    }
