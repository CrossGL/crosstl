"""Run a small set of compiler and CPU tests with the coverage job's pinned Mojo."""

import ast
import os
import shutil
from pathlib import Path

_TRANSLATOR = "tests/test_translator"
_NUMERIC = (
    f"{_TRANSLATOR}/test_mojo_numeric_functions.py::test_every_case_builds_with_mojo"
)


def selected_tests(root):
    """Add the counter and divmod tests only on revisions that contain them."""
    tests = [
        "tests/coverage/test_mojo_masks.py::test_mojo_boolean_vectors_on_cpu",
        f"{_TRANSLATOR}/test_mojo_builtin_reads.py"
        "::test_sm_id_kernel_compiles_with_mojo",
        f"{_NUMERIC}[scalb]",
        f"{_TRANSLATOR}/test_mojo_output_arguments.py"
        "::test_copied_arguments_have_their_glsl_values",
        f"{_TRANSLATOR}/test_mojo_kernel_state.py"
        "::test_compare_exchange_returns_the_old_value_on_both_paths",
    ]
    buffers = f"{_TRANSLATOR}/test_mojo_hlsl_buffer_objects.py"
    counter = "test_mojo_counter_updates_on_the_host"
    module = ast.parse((root / buffers).read_text(encoding="utf-8"))
    if any(isinstance(f, ast.FunctionDef) and f.name == counter for f in module.body):
        tests.append(f"{buffers}::{counter}")
    divmod_path = "tests/test_backend/test_mojo/test_divmod.py"
    if (root / divmod_path).is_file():
        tests.append(f"{divmod_path}::test_divmod_words_against_native_mojo")
        tests.append(f"{_NUMERIC}[divmod]")
    return tests


class _RequiredTests:
    """A skip is normally successful in pytest, even if no test ran."""

    def __init__(self, tests):
        self.missing = set(tests)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.missing.discard(report.nodeid)


def main():
    import pytest

    # Only this process and its children need Mojo on PATH. Keep the Python
    # that already loaded CrossTL and pytest, outside the compiler's venv.
    compiler = Path(os.environ["CROSSTL_COVERAGE_MOJO"])
    os.environ["PATH"] = os.pathsep.join((str(compiler.parent), os.environ["PATH"]))
    if shutil.which("mojo") != str(compiler):
        raise SystemExit(f"Cannot run the pinned Mojo compiler at {compiler}")

    tests = selected_tests(Path.cwd())
    required = _RequiredTests(tests)
    status = pytest.main(
        ["-v", "-rs", "--no-header", "-p", "no:cacheprovider", *tests],
        plugins=[required],
    )
    if status:
        raise SystemExit(status)
    if required.missing:
        missing = "\n".join(sorted(required.missing))
        raise SystemExit(f"Native Mojo tests did not run\n{missing}")


if __name__ == "__main__":
    main()
