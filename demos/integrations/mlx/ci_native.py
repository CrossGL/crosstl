"""Select the heavy MLX jobs that run the translator's own native checks.

Over 200 test files of ``tests/test_translator`` and ``tests/test_backend`` skip
their Metal, Direct3D or Mesa checks unless a variable requires them, and only
``NATIVE_JOBS`` set those variables. A merge-queue group that changes the
translator runs these jobs, so a change that breaks one of the checks leaves the
queue instead of failing the nightly run on ``main``. In ``portable-host`` the
group skips the steps that read the MLX sources (``FULL_TIER``): they take half
of the job's hour, and a group must stay near 25 minutes.

The checks execute HLSL, GLSL and Metal only. A change confined to the readers
and writers of the other languages cannot alter them and selects no job.
"""

import re
from fnmatch import fnmatchcase
from pathlib import Path

NATIVE_JOBS = ("directx", "metal", "opengl", "portable-host", "translator-native")
# The condition of the step that prepares the MLX sources in ``portable-host``.
# Every step that reads them runs only after that step succeeded.
FULL_TIER = "needs.ci-plan.outputs.heavy == 'true'"
NATIVE_PATHS = (
    "crosstl/**",
    "tests/**",
    "tools/**",
    ".github/actions/**",
    ".github/workflows/demo-project-testing.yml",
    "conftest.py",
    "pyproject.toml",
)
OTHER_LANGUAGES = (
    "cuda",
    "hip",
    "mojo",
    "opencl",
    "rust",
    "slang",
    "spirv",
    "webgl",
    "wgsl",
)
OTHER_PATHS = (
    "tests/conformance/**",
    "tests/coverage/**",
    "tests/tracker/**",
    "tools/coverage/**",
    "tools/tracker/**",
    *(f"tests/test_backend/test_{language}/**" for language in OTHER_LANGUAGES),
)
OTHER_SOURCES = tuple(
    pattern
    for language in OTHER_LANGUAGES
    for pattern in (
        f"crosstl/backend/{language}/**",
        f"crosstl/translator/codegen/{language}_*",
    )
)
# These name every reader and writer without using them for another language.
REGISTRIES = frozenset(
    {"crosstl/translator/codegen/__init__.py", "crosstl/translator/source_registry.py"}
)
_FROM = re.compile(r"^[ \t]*from (\.*)([\w.]*) import (\([^)]*\)|[^\n]*)", re.M)
_IMPORT = re.compile(r"^[ \t]*import ([\w., \t]+)", re.M)
_NAME = re.compile(r"[\w.]+")


def _matches(path, patterns):
    return any(fnmatchcase(path.lower(), pattern.lower()) for pattern in patterns)


def imported_modules(root):
    """Return the path of each CrossTL module with the names that it imports.

    ``from .a import b`` yields both ``a`` and ``a.b``, written from the root of
    the repository, because the text does not say whether ``b`` is a module.
    """
    modules = {}
    for path in sorted(Path(root, "crosstl").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        folder = path.relative_to(root).parts[:-1]
        names = {
            name for found in _IMPORT.findall(text) for name in _NAME.findall(found)
        }
        for dots, module, members in _FROM.findall(text):
            parents = folder[: len(folder) - len(dots) + 1] if dots else ()
            base = ".".join((*parents, *filter(None, [module])))
            names.add(base)
            names.update(f"{base}.{member}" for member in _NAME.findall(members))
        modules[path.relative_to(root).as_posix()] = names
    return modules


def serves_native_targets(path, imports):
    """Report whether a module of another language is imported outside of them.

    A few of these modules also serve the native targets, such as the one that
    orders conditional effects, or are imported by a module that does.
    """
    seen, pending = set(), [path]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        name = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        for module, names in imports.items():
            if module in REGISTRIES or name not in names:
                continue
            if not _matches(module, OTHER_SOURCES):
                return True
            pending.append(module)
    return False


def native_jobs(paths, root="."):
    """Return the jobs whose native checks a change to ``paths`` can alter."""
    paths = [path for path in paths if _matches(path, NATIVE_PATHS)]
    paths = [path for path in paths if not _matches(path, OTHER_PATHS)]
    others = [path for path in paths if _matches(path, OTHER_SOURCES)]
    if len(others) == len(paths):
        imports = imported_modules(root) if others else {}
        if not any(serves_native_targets(path, imports) for path in others):
            return ()
    return NATIVE_JOBS
