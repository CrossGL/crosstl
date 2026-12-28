"""Run a CI selection whose tests must all execute, even when a device is missing."""

import sys
from pathlib import Path


class _Required:
    def __init__(self):
        self.missing = set()

    def pytest_collectreport(self, report):
        # An import-time skip can remove an entire module from the selection.
        if report.skipped:
            self.missing.add(report.nodeid)

    def pytest_collection_finish(self, session):
        self.missing.update(item.nodeid for item in session.items)
        # A renamed selector could leave only the adapter tests in a two-file device run.
        selected = {item.path.resolve() for item in session.items}
        for arg in session.config.args:
            path = Path(arg.partition("::")[0])
            if path.is_file() and path.resolve() not in selected:
                self.missing.add(arg)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.missing.discard(report.nodeid)


def main():
    import pytest

    required = _Required()
    status = pytest.main(sys.argv[1:], plugins=[required])
    if status:
        raise SystemExit(status)
    if required.missing:
        missing = "\n".join(sorted(required.missing))
        raise SystemExit(f"Required tests did not run\n{missing}")


if __name__ == "__main__":
    main()
