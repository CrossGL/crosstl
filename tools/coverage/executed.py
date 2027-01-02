"""Execution verdicts kept from one coverage run to the next.

Running a compute probe and its translation (:mod:`.execution`) takes most of a coverage leg's time, and from one
commit to the next CrossTL writes almost every translation the same. A run that ``CROSSTL_COVERAGE_EXECUTIONS`` names a
directory for files each verdict it judges under a digest of everything the run depends on, and a later run with the
same digest takes the verdict instead of running the two probes again:

- both languages and both sources, the native probe and the translation;
- the feature, whose types choose the inputs and the exact words a result may also match;
- the runtimes the run selects, with the identity each one's driver reports (:func:`tests.conformance.runtimes.provision`),
  so another Mesa build or another device runs every probe again;
- the versions of the compilers that lower either language and SPIR-V;
- the code that runs the probes (:func:`code_files`): ``tools/coverage/execution.py`` and every module of the coverage
  engine (``tools/coverage``) and the conformance harness (``tests/conformance``) it imports or starts with
  ``python -m``, directly or through another one, with the files of those two folders that are not Python, apart from
  the data only the conformance suite's own tests read (:data:`TEST_DATA`);
- the Python version, the version of every installed distribution (NumPy draws the inputs, and the OpenGL and WebGPU
  runtimes are Python packages) and the operating system's release, which ships the GPU drivers on macOS and
  Windows, so a change to any of them runs every probe again.

A change to the rest of the coverage engine, such as a feature list, a probe template or the report, changes a verdict
only through the sources it writes, which the digest already holds, so it does not run the probes it leaves alone again.

Only a result the runtime judged is kept: one that ran gives the same verdict for the same inputs, while a probe the
harness recorded no run of may run next time. The directory keeps only the verdicts the latest run used, as the
validation verdicts do (:mod:`.runner`), and a verdict is written aside and renamed, so a reader never sees half of it.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import platform
import re
import sys
import time
from dataclasses import replace
from importlib import metadata
from pathlib import Path

from . import validators
from .model import Result

EXECUTIONS = "CROSSTL_COVERAGE_EXECUTIONS"
ROOT = Path(__file__).resolve().parents[2]
# The folders of the code a verdict depends on besides the sources: the coverage engine and the conformance harness.
CODE = (ROOT / "tools" / "coverage", ROOT / "tests" / "conformance")
# The module that runs the probes; :func:`code_files` follows its imports.
ENTRY = ROOT / "tools" / "coverage" / "execution.py"
# Folders of the conformance harness whose files only its own tests and tools read: the sources of its cases (a
# coverage probe names its own, :func:`.execution._case`), its fuzzing, corpus and inventory data, its scoreboards and
# its module size budgets. Their Python modules still count when the probes' code imports them.
TEST_DATA = tuple(
    ROOT / "tests" / "conformance" / name
    for name in (
        "cases",
        "corpus",
        "defect_probes",
        "fuzz",
        "inventory",
        "scoreboards",
        "size_budgets",
    )
)
# A string that names a module, such as the one after ``python -m``.
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
# The fields of a result that :func:`.execution.run` sets.
FIELDS = ("outcome", "detail", "runtime", "unrun")


def _module_file(root: Path, dotted: str) -> Path | None:
    base = root.joinpath(*dotted.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _named_modules(root: Path, path: Path) -> set[Path]:
    """The files under ``root`` of the modules ``path`` imports, anywhere in it, or names in a string."""
    package = list(path.relative_to(root).parts[:-1])
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            names.append(module)
            names.extend(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _DOTTED.fullmatch(node.value):
                names.append(node.value)
    found = set()
    for name in names:
        parts = name.split(".")
        # Importing a.b.c runs a/__init__.py and a/b/__init__.py first.
        for end in range(1, len(parts) + 1):
            module = _module_file(root, ".".join(parts[:end]))
            if module is not None:
                found.add(module)
    return found


def reached(
    entry: Path, root: Path, folders: tuple[Path, ...], data: tuple[Path, ...] = ()
) -> list[Path]:
    """``entry``, the modules in ``folders`` it reaches, and the files in ``folders`` that are not Python or in ``data``.

    A module counts when one that counts imports it, at the top or inside a function, or names it in a string, which is
    how ``python -m`` starts one, so the list errs towards more files rather than fewer.
    """

    def inside(path: Path, places: tuple[Path, ...]) -> bool:
        return any(path.is_relative_to(place) for place in places)

    modules, pending = set(), [entry]
    while pending:
        path = pending.pop()
        if path not in modules:
            modules.add(path)
            pending.extend(
                module
                for module in _named_modules(root, path)
                if inside(module, folders)
            )
    others = {
        path
        for folder in folders
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix not in (".py", ".pyc")
        and "__pycache__" not in path.parts
        and not inside(path, data)
    }
    return sorted(modules | others)


def code_files() -> list[Path]:
    """The files of :data:`CODE` an execution verdict depends on, from :data:`ENTRY`; see :func:`reached`."""
    return reached(ENTRY, ROOT, CODE, TEST_DATA)


def distributions() -> str:
    """Every installed distribution with its version, one per line, sorted."""
    return "\n".join(
        sorted(
            {
                f"{(dist.metadata['Name'] or '').lower()}=={dist.version}"
                for dist in metadata.distributions()
            }
        )
    )


@functools.lru_cache(maxsize=None)
def code_digest() -> str:
    """A digest of :func:`code_files`, the Python version, :func:`distributions` and the platform."""
    digest = hashlib.sha256(
        sys.version.encode() + b"\0" + platform.platform().encode() + b"\0"
    )
    digest.update(distributions().encode() + b"\0")
    for path in code_files():
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def _compilers(language: str) -> str:
    tools = dict.fromkeys(
        [*validators.toolchain(language), *validators.toolchain("spirv")]
    )
    return "\n".join(f"{tool}={validators.version(tool)}" for tool in tools)


class Kept:
    """The verdicts in ``folder`` for a run on the ``runtimes`` the harness selects, with driver ``identities``."""

    def __init__(self, folder: Path, runtimes: str, identities: str):
        self.folder = folder
        self.context = "\0".join((runtimes, identities, code_digest()))
        self.started = time.time()

    def _path(self, result: Result, languages: tuple[str, ...]) -> Path:
        compilers = [_compilers(language) for language in languages]
        if "hlsl" in languages and result.feature.target == validators.HLSL_PREVIEW:
            # Release DXC measures the wave layout and the preview compiles both queries.
            compilers.append("dxc-preview=" + validators.version("dxc-preview"))
        parts = (
            self.context,
            *languages,
            *compilers,
            repr(result.feature),
            result.direction,
            result.into,
            str(result.storage_offset),
            result.storage_format,
            result.partner_target,
            *result.sources,
        )
        return self.folder / hashlib.sha256("\0".join(parts).encode()).hexdigest()

    def lookup(self, result: Result, languages: tuple[str, ...]) -> Result | None:
        """``result`` with the verdict a run kept for it, or ``None``."""
        path = self._path(result, languages)
        try:
            kept = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            return None
        # A verdict this run used survives forget_unused.
        os.utime(path)
        return replace(result, **{name: kept[name] for name in FIELDS})

    def store(self, result: Result, languages: tuple[str, ...], judged: Result) -> None:
        """Keep ``judged``, the verdict of ``result``'s run, when the runtime gave one."""
        if not judged.runtime:
            return
        path = self._path(result, languages)
        partial = path.with_suffix(f".{os.getpid()}")
        partial.write_text(json.dumps({name: getattr(judged, name) for name in FIELDS}))
        partial.replace(path)

    def forget_unused(self) -> None:
        """Delete the verdicts this run neither used nor wrote."""
        for path in self.folder.iterdir():
            # One second of slack covers file systems that store whole-second times.
            if path.stat().st_mtime < self.started - 1:
                path.unlink()


def open_kept(runtimes: str, identities: str) -> Kept | None:
    """The kept verdicts for this run, or ``None`` when ``CROSSTL_COVERAGE_EXECUTIONS`` is unset."""
    folder = os.environ.get(EXECUTIONS)
    if not folder:
        return None
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Kept(Path(folder), runtimes, identities)
