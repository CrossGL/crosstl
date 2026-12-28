# Contributing to CrossTL

Thank you for helping. This guide covers setting up a checkout, running the
tests, and getting a pull request merged. Please follow the
[code of conduct](.github/CODE_OF_CONDUCT.md).

## Setup

CrossTL needs Python 3.11 or later.

```bash
git clone https://github.com/CrossGL/crosstl.git
cd crosstl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]" pre-commit
pre-commit install
```

`pre-commit` runs black, isort, ruff and the repository checks on the files
you commit. Run `pre-commit run --all-files` before your first push if you
installed it late. GitHub Actions runs the pinned formatting and lint hooks
on changed files in pull requests and the merge queue. Lint checks the whole
tree weekly, on manual runs and when the hook configuration changes. The test
workflows cover the local test hooks.

Lint shows the diff when a hook rewrites a file. Run the hooks locally, review
the diff and commit the fixes on your branch. Leave the shared pre-commit.ci
integration disabled. To refresh hook versions, run `pre-commit autoupdate`
and review the full-tree check before merging the update.

Native validators are optional. Tests that need glslang, DXC, SPIRV-Tools or
the Metal toolchain are skipped when the tool is missing, and CI runs them on
Linux, Windows and macOS.

## Tests

Run the tests for the code you changed first, then the wider suite:

```bash
pytest tests/test_translator/test_parser.py -q                 # one file
pytest tests/test_translator/test_parser.py -q -k struct       # matching tests
pytest tests/test_translator tests/test_backend -n auto -q     # translator and backends
pytest tests -n auto -q                                        # everything
```

Translator tests live in `tests/test_translator`, importer tests for each
source language in `tests/test_backend/test_<language>`, and differential
conformance checks in `tests/conformance`. [TESTING.md](.github/TESTING.md)
describes what CI runs on each platform.

## Adding a feature

Most changes touch one importer (`crosstl/backend/<language>`) or one code
generator (`crosstl/translator/codegen`). Add a test next to the existing ones
for that language that translates a small input and checks the output, or the
diagnostic when the input cannot be expressed. Unsupported constructs must
raise a diagnostic rather than produce partial output.

Changes to the CrossGL language itself update the parser, every code generator
and importer that handles the construct, and the examples under `examples/` in
the same pull request.

Coverage is measured, so there is no support table to edit. The Coverage
workflow writes a probe for every built-in in each language's pinned upstream
feature list and for a set of language constructs (types, operators, control
flow, resources, compute and stages), translates it, and checks the result
with the language's reference tool. A comment on your pull request lists the
scores and features your change moves against `main`. Once it is on `main`, the
Coverage workflow closes the `coverage` issues whose probes now pass. Each of
those issues gives the command that reproduces it, for example:

```bash
python -m tools.coverage run --backend hlsl --direction input --feature WaveActiveSum --keep probes
python -m tools.coverage tools    # which reference tools are installed
```

`--keep` writes the probe and CrossTL's translations of it to
`probes/<language>-<direction>/<feature>/`. A language whose reference tool is
not installed comes out untested. With `--execute`, the Metal, GLSL and SPIR-V
compute probes also run on a local GPU or Mesa runtime through the conformance
harness, as CI does, and so do the HLSL, Slang, WGSL and Rust ones, compiled to
SPIR-V by DXC, slangc, naga or rust-gpu; a result the native probe does not
compute is wrong.

## Picking an issue

- [`good first issue`](https://github.com/CrossGL/crosstl/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee)
  is small, well scoped, and can be checked with free tools on any computer.
- [`help wanted`](https://github.com/CrossGL/crosstl/issues?q=is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee)
  is larger, and just as welcome.

Say in the issue that you would like to work on it, or that you have a fix, and
it is assigned to you, usually within a minute, so nobody else starts on it. If
your words were not understood, comment `/take` on its own line. `/drop` gives
the issue back if you change your mind. Ask in the issue when something in it is
unclear.

The other labels help you choose:

| Label | Meaning |
|---|---|
| `backend:<language>`, `direction:` | The language, and whether importing or generating it is concerned |
| `area:<part>` | The part of the code |
| `priority:high`, `medium`, `low` | How much the issue holds CrossTL back |
| `effort:small`, `medium`, `large` | An hour or two, a day or so, or several pull requests |
| `automated` | Found by a scheduled check, which closes the issue once the problem is gone |
| `limitation` | The target language cannot express it, so a clear diagnostic is the right result |

Every issue belongs to a [milestone](https://github.com/CrossGL/crosstl/milestones),
which says what fixing it brings closer, and to an epic, which collects the
work on one language or area. [`epic`](https://github.com/CrossGL/crosstl/labels/epic)
lists them, and `.github/roadmap.yml` defines them.

Most issues are filed by the Issue tracker workflow, from the coverage tables,
real programs, the conformance suite, fuzzing and failing scheduled jobs.
It groups translation failures by cause, including those affecting only one
feature. A refused operation that the CrossGL IR cannot express shares its
output issue with the affected backend. A wrong result in a translation pair
gets its own issue even if the source or target row refuses the operation.

An untested native probe can also point to a problem with the test itself.
The tracker groups rejected probes by language, missing comparisons by
language and device, and missing matrix tools by toolchain. When a matrix
reference runs but validation or the harness stops the translated shader,
the tracker groups the affected routes by target and device. A matching
diagnostic on the target's own probe stays with that probe's report.
If only the translation fails to produce SPIR-V, the tracker checks for
an internal compiler error or invalid generated code before reporting it.
Reproduce the failure with the same compiler and target environment.

A damaged native readback on OpenCL, GLSL ES or WebGPU also leaves the
comparison unverified. The tracker distinguishes a failed readback from a
missing device. For `short-circuit-logic` it checks the expected pattern of
writes, including the lanes meant to stay untouched.

Reproduce a probe with the command in its issue and check the reference
compiler or runtime first. An output that compiles still needs its own
runtime check before an execution gap can close. A mismatch proves that the
comparison ran and is tracked separately as a wrong result. A matrix failure
found by running the translation stays open until that feature succeeds on
the same runtime. Running a different probe in the same pair leaves it pending.

The daily tracker checks the measured commits of the coverage rows and the
translation matrix separately. An older result can identify a new issue even
when work on `main` moved ahead of the measurement. The report links to the
tested revision. The tracker updates or closes existing reports only after a
current measurement or when it can verify that intervening changes left the
inputs untouched. An unknown or unrelated revision leaves its issues pending.

To preview coverage issue changes, fetch the index together with the feature
files it names. The tracker files up to 25 new issues per run in priority
order. Additional findings wait for the next run.

```bash
git fetch origin coverage
report=$(mktemp -d)
git archive FETCH_HEAD coverage.json features | tar -x -C "$report"
python -m tools.tracker file --coverage "$report/coverage.json"
```

Adding `--apply` makes the changes, so leave it out. If an automated issue
describes something a target can never do, a maintainer adds `limitation` and
closes it, and it is not filed again.

For corpus issues, the checker, translation and timing are separate
measurements. A missing validator or failed harness leaves shader issues
open until the affected checks run again. The latency report lists every
slow target for each program, including time spent diagnosing unsupported
inputs. To inspect one downloaded `results.jsonl` file locally, run

```bash
python -m tools.tracker file --corpus results.jsonl --show corpus-check/
python -m tools.tracker file --corpus results.jsonl --show latency/
```

## Pull requests

Open the pull request against `main`. Required checks run on every push:
translator, backend, complete-suite, example and demo tests on Linux, macOS and
Windows, plus Lint and Coverage. Once they pass and a maintainer has reviewed
the change, it joins the merge queue, which tests the exact commit that will
land, and is squash-merged. A few minutes after a push, a pull request without
labels gets the `backend:`, `direction:` and `area:` labels of the files it
changes. A pull request with no activity for 14 days is marked `stale` and
closed 7 days later; any push or comment resets the clock.

Keep a pull request to one change. Write commit messages and the pull request
title in the imperative, describing the behavior that changes ("Reject
recursive functions in the Metal generator"), with a body that says why.

A change that people who install CrossTL would notice adds its changelog entry
as a new file, `changelog.d/<name>.<kind>.md`, where `<kind>` is `breaking`,
`added`, `improved`, `fixed` or `removed`. Write one or two sentences on what
changed for them, for example in `changelog.d/hip-realtime-clock.fixed.md`:

```markdown
HIP output writes CrossGL's `clockRealtimeEXT()` as `wall_clock64()`, HIP's
constant-rate device clock. It used to copy the call into the output, where
hipcc rejected the undeclared identifier (#4414).
```

Pull requests that edit `CHANGELOG.md` itself conflict with each other in the
merge queue; new files do not. The entries move into `CHANGELOG.md` when a
release is prepared, and `python tools/changelog.py check` validates them.
