# Testing and CI

CI separates portable Python tests from checks that need a native toolchain or
GPU runtime. Every pull request gets Linux, macOS and Windows results, so a
contributor without a Mac or a Windows machine can still land a change that
touches Metal or Direct3D.

## Tiers

- **Pull request tier.** Runs on every push.
  - Translator and backend tests for every component on Python 3.11 and
    3.15 on Ubuntu, plus sharded macOS and Windows jobs that run every
    component on Python 3.13. The 3.11 run is the complete core suite's, so
    the translator and backend workflows add only the 3.15 legs.
  - The complete core suite, on Python 3.11.
  - Shader validators and runtime parity on all three platforms.
  - Native Direct3D and Metal smoke checks.
  - The example matrix.
  - The MLX translation and numerical smoke job.
  - Coverage measurement, with a dry run of the issue changes it would make.
  - Path-filtered demo workflows for the files they cover.
- **Merge queue tier.** The `merge_group` event runs each gating workflow once
  more on the exact commit that will land on `main`. That run covers every
  supported Python version (3.11 through 3.15) once: the Complete Test Suite
  runs every test on Python 3.11, and the translator and backend workflows run
  their whole suites on the other versions. It also runs the MLX smoke job.
  A group that changes the translator, its HLSL, GLSL or Metal support or the
  tests also runs the translator's native checks on Direct3D, Metal and Mesa:
  the tests that skip unless a `CROSTL_REQUIRE_*` or `CROSTL_RUN_*` variable is
  set (`demos/integrations/mlx/ci_native.py`). The full MLX native, parity,
  corpus and host tier runs in the queue only when the group changes
  `demos/integrations/mlx/**` or the MLX workflow, as for pushes to `main`. A
  pull request merges only when this run passes.
- **Scoped tests.** A test marked `mlx_model` reads only the files under
  `demos/integrations/mlx/`. On pull requests and in the merge queue the
  Complete Test Suite deselects it when the change touches no file there and
  none of the files `tools/pytest_scope.py` lists as affecting every test
  (`pyproject.toml`, `conftest.py`, the workflow and the plugin): the test
  would give the result it gave on the commit the change builds on. The
  `ci:full` label, pushes to `main` the queue did not test, the nightly run
  and dispatched runs run every test.
- **Main and nightly.** Pushes to `main` publish coverage. The translator,
  backend, complete and examples workflows skip a push whose commits already
  passed the merge queue, and run in full for any other commit. Conformance,
  the corpus and ComputeSharp report no required check, so they do not run in
  the merge queue: conformance and ComputeSharp test the push to `main`, and
  the corpus tests `main` nightly.
  The MLX tier, the Complete Test Suite, conformance, the corpus and
  coverage also run nightly, and fuzzing runs weekly. The nightly coverage
  run also measures the translation matrix; because GitHub starts it hours
  late, a push to `main` that finds the published matrix more than six hours
  old starts a manual coverage run, which measures it as well.
  A late matrix can update the published cells while keeping newer rows.
  The Linux and Metal jobs use `--group-by-compiler` to measure the Metal
  to WebGL cell on macOS. Xcode checks the Metal fragment probes that read
  uniforms. The same pinned glslang release checks the WebGL translations
  on both hosts. Linux keeps the direct WebGL rows and their driver checks.
  If a branch read or revision comparison fails, the existing publication
  stays in place. Each issue job checks that its report is still published
  before reconciling any issues.

A maintainer can request the merge-queue tier on a pull request before
queueing it. The `ci:full` label applies from the next push, and
`gh workflow run demo-project-testing.yml --ref <branch>` starts one full MLX
run at once.

CrossTL supports every released Python version that has not reached end of
life. When a version reaches end of life, raise `requires-python` in
`pyproject.toml` and remove it from the workflow matrices. Add a new version
once it is released.

## Required checks

Each gating workflow ends in a single `result` job that fails when any job it
waits for fails or is cancelled. Jobs the selected tier skips do not fail it.
The merge queue requires:

- `Translator Tests result`
- `Backend Tests result`
- `Complete Test Suite result`
- `Examples Test result`
- `Coverage result`
- `Lint result`
- `MLX validation result`

The Complete Test Suite runs the Windows parity tests in the Direct3D 12
smoke job after installing DXC. The adapter tests check the verification
pipeline. The smoke test also translates, compiles and reads back three
shaders. CI sets `CROSSTL_REQUIRE_DIRECTX_SMOKE=1` so an unavailable
device fails that job. For the adapter and device selections that require
every case to run, `python -m tools.pytest_required` accepts pytest's
arguments and fails if a selected case skips.

The CUDA and HIP coverage jobs compile a translated GLSL shader with
`nvcc` or `hipcc` and check that the host can find the kernel and buffers
by name in the resulting module. These checks need the vendor compilers
but no GPU. They do not measure device execution.

Scheduled and manual Complete Test Suite runs also use the pinned `nvcc`
and `hipcc` to compile native samples, round trips and generated kernels.
The output checks include union layout, globals, native vector names and
layered cube surfaces. The Native frontend jobs require every selected
test to run and save failing pytest diagnostics
in `frontend-smoke-nvcc` or `frontend-smoke-hipcc`. The HIP job sets
`HCC_AMDGPU_TARGET=gfx1100` for a host without an AMD device. The tracker
reports repeated failures separately for each compiler. Coverage can still
publish independently.

Linux coverage uses Tint and Dawn on Vulkan to check WGSL subgroup
election and workgroup arrays. It also checks that an inverted vote, a
changed first lane and a write past the last lane all fail comparison.
For the HLSL, Slang and WGSL routes through SPIR-V, Linux coverage
checks buffer bindings and workgroup sizes, and runs shaders on
lavapipe to verify that replacing sine with cosine changes the result.

For the eight Slang traversal queries the same job fetches the pinned OptiX
9.1.0 headers into the runner's temporary directory. It requires slangc and
nvcc to compile all 16 input and output probes and checks their closest-hit
PTX before measuring coverage. No ray tracing device is exercised.

Scheduled and manual Linux coverage runs also validate complete WGSL
round trips with Naga after uploading the coverage measurements. The
storage block checks compile GLSL, HLSL and Slang outputs and validate
SPIR-V from Slang and the assembler. Set `CROSSTL_REQUIRE_WGSL_VALIDATORS=1`
to require these tools when running the WGSL importer tests locally.

A gating workflow runs on every pull request and uses a planning job, not a
`paths` filter, to skip work, so its `result` job always reports.

GitHub starts no `pull_request` workflow when the message of the head commit
contains `[skip ci]`, `[ci skip]`, `[no ci]`, `[skip actions]` or
`[actions skip]`. Such a pull request reports none of the required checks and
cannot join the merge queue. Starting the workflows with `gh workflow run`
does not help, because a dispatched run does not report into the pull request.
Push a commit without the marker instead. When the branch is behind `main`,
`gh pr update-branch <number>` makes one by merging `main` into it.

## Workflows

| Workflow | Checks |
|---|---|
| `translator-tests.yml` | Parser, type checker and code generators; the general tests on Linux and every test on Windows run in three shards each, and every test on macOS in two |
| `backend-tests.yml` | Importers for each source language |
| `full-tests.yml` | The whole suite, split by test id into twelve shards (`tools/pytest_shard.py`), less the scoped tests a pull request or merge group cannot affect (`tools/pytest_scope.py`); shader validators; runtime parity with Mesa OpenGL and Vulkan on Linux, Metal on macOS and Direct3D on Windows; native compiler smoke tests |
| `examples-test.yml` | Every example translated to each backend its category supports (`examples/test.py`); a backend may refuse only the pairs listed in its `EXPECTED_REJECTIONS` |
| `coverage.yml` | Backend coverage, published to the [`coverage` branch](https://github.com/CrossGL/crosstl/blob/coverage/COVERAGE.md); `coverage-comment.yml` then comments a pull request's change against `main`. Its Windows job runs the HLSL compute probes on Direct3D 12 WARP, on pushes to `main`, nightly, and on pull requests that change the coverage engine, HLSL's front end or generator modules, or the files the D3D12 runtime executes with, but never in the merge queue (`tools/coverage/legs.py`) |
| `lint.yml` | The pinned hooks in `.pre-commit-config.yaml`, except the local test hooks, on changed files in pull requests and the merge queue. Hook configuration changes, weekly runs and manual runs check the entire tree |
| `demo-project-testing.yml` | The MLX port: smoke tier on pull requests, native checks of the translator in the merge queue, full native, parity, corpus and host tier on `main` and nightly |
| `computesharp.yml` | The ComputeSharp port: the upstream tests on Direct3D WARP on Windows as the baseline, and the translated tests on Metal on macOS and on Mesa OpenGL on Linux; its plan job skips the port's jobs when a change cannot affect it, and it ends in one `ComputeSharp validation result` check |
| `conformance.yml` | Differential execution of `tests/conformance`; Linux on pull requests, all three platforms on `main` and nightly |
| `corpus.yml` | The pinned third-party corpus in `tests/conformance/corpus` |
| `fuzz.yml` | Weekly crash fuzzing of every importer |
| `demo.yml`, `native-host-loader.yml`, `deferred-native-compilation.yml` | The open-source porting demo and the native host contracts, for changes to their paths |
| `docs.yml` | Sphinx builds the docs and language pages with warnings treated as errors. With GitHub Actions selected under Settings → Pages and no custom domain, a push or manual run at the current tip of CrossGL/crosstl main publishes the HTML to GitHub Pages. The build runs even when Pages is disabled. |
| `release.yml` | Distribution builds for packaging changes, and publishing from a release tag (see [RELEASING.md](RELEASING.md)) |
| `issue-tracker.yml` | Daily: files, updates and closes the issues for what the other workflows measured, and puts open issues in the milestones and epics of `.github/roadmap.yml` (`tools/tracker`); a pull request that changes the tracker prints the changes instead |
| `issue-triage.yml` | Labels a new issue with the languages chosen in its form, and assigns an issue to whoever comments `/take` on it or asks for it in their own words |
| `labels.yml` | Syncs the labels in `.github/labels.yml` |
| `pull-request-labels.yml` | When a pull request's Coverage run starts, and hourly: labels each open pull request that has none from the paths it changes |
| `stale-prs.yml` | Daily: marks pull requests stale after 14 days without activity and closes them 7 days later; issues are left alone |
| `orphaned-runs.yml` | On every merge group, then every 5 minutes while the queue has groups: cancels the runs of merge groups the queue has discarded, the runs of pull requests that merged or closed, merge-group runs that already have a failed job, so the queue drops a failing entry without waiting for its slowest leg, and the runs of groups that cannot land because they are, or are built on, a group whose required check failed (`tools/orphaned_runs.py`) |

The workflow files and their header comments describe each job's steps,
toolchain pins and timeouts.

### Issue tracker measurements

A job that fails on consecutive scheduled runs can produce an issue.
If a job is cancelled between two failures, the tracker can still report
the two failures. It requires three first attempts of the same scheduled
workflow on `main` and a unique match for the job and step in all three.
The cancelled step supplies no evidence of a failure or recovery.
Missing or skipped jobs and repeated cancellations do not qualify.
When the job is uniquely identified, its issue links to an example and
the run's artifacts at the measured commit. A matrix report links to one
of its affected jobs. Check that step's log for the command and
the artifact name before downloading a large suite of results. Repeated
failures keep the original example until the report changes. A passing
job that skipped the affected step cannot resolve the issue. If only one
run identified a failing step, that step must still pass on a later run.

When the next scheduled run is still running, an identical job and step
that already failed again can move an eligible report ahead of tied
reports from the same workflow. This requires unique job and step names
on first attempts from the same repository and branch. An unfinished run
cannot create a new finding, change a diagnosis or close an issue.

When Coverage publishes a result for the current tip of main, it also
checks unclaimed reports from the issue tracker. It closes a report only
if this run measured every listed item and the tracker confirms the fix.
A matrix or backend row carried over from another revision cannot close
a report. A new merge or publication stops the remaining changes.

The daily tracker reads the published coverage branch and the newest
completed scheduled or manual run on `main` with usable artifacts for each
of Corpus and Fuzz. A run that failed its checks can still supply results.
`tools.tracker.artifacts` downloads each candidate separately so a partial
download cannot mix revisions. The job summary records the runs and commits.

Scheduled Corpus and Conformance jobs check the uploaded results against
every cell in their platform's committed scoreboard. A smaller selection of
corpus inputs, missing generated kernels or a compile-only run in place of
a required runtime can otherwise pass the checks for the selected scope.
The jobs still upload partial results on failure. Pull requests and manual
runs keep their selected scope.

Within a priority, the tracker files directly observed regressions, unstable
translations and incorrect device results before ranking other reports by
the number of affected cases. A job failure, an older coverage snapshot
whose checker may have changed or an unavailable device cannot establish a
wrong result. The daily filing limit and the keys of existing issues stay
the same.

The issue changes summary lists up to 200 deferred findings in filing
order. Each row gives the priority, evidence, ranking weight, measured
revision and issue key. `direct` marks a verified regression or failed
comparison. `historical` marks an older measurement that can only open
new issues. A dash means that field is unavailable. Each run recomputes
the list from its measurements and the issues already filed.

Download the run's `measured` artifact and extract it into `measured/`.
To inspect one report, copy its key into the relevant command below.
For example, run
`python -m tools.tracker file --coverage measured/coverage/coverage.json --show matrix/slang/`
to preview Slang matrix reports. Scheduled jobs use
`python -m tools.tracker file --runs --show run/` and read the current
GitHub Actions history, which may have changed since the listed revision.

When the source also fails a numerical check, its result normally keeps
the translated result out of the first group. An exception applies if
strict and relaxed translations return identical output with more wrong
values than the strict source on the same device, inputs and unambiguous
rule. Subtracting the source count gives a lower bound on additional
mismatches even when the first differences occur in a different order.

Coverage also records why an original probe could not be checked. To see
these findings without contacting the issue API, run
`python -m tools.tracker file --coverage published/coverage.json --show probe/`
with the published feature files beside the index. Use `--show pair-check/`
for missing tools and failed matrix probes. WebGL needs separate source
probes that use uniform arrays. The tracker groups a missing builder or a
rejected source probe by source language and waits for a verdict in each
affected cell before closing the report. CI checks the row and matrix
revisions separately against `GITHUB_SHA`. An older snapshot, an unmeasured
direction or a different device cannot resolve a missing check. Reserved
instructions, alternate encodings, nonrepeatable kernels and explicit
extension limitations stay outside the reports.
When the target supplies the comparison shader in place of a native source,
a change to that reference builder requires a fresh measurement before
filing a mismatch. Independent native comparisons can still be reported.

Conformance also runs on pushes to `main`. The tracker reads the latest
run's `translated/results.jsonl` files across all platforms. A new case can
fail before it enters a committed scoreboard, even if the run passed its
regression checks. Each case has one issue across targets and compiler
settings. A failure of the untranslated source gives context when the inputs
match. It cannot open an issue by itself. A typed refusal is a regression
only if the same cell previously translated successfully with matching
shader, input and specialization constant hashes. A changed case can still
reveal a new failure. Clearing a live failure requires a fresh measurement
of the original inputs. If multiple versions of one case fail, the tracker
can confirm their recoveries in separate runs.

To preview a downloaded run, put its `conformance-ci-*` artifacts in
`measured/conformance` and run
`python -m tools.tracker file --conformance measured/conformance --show conformance/`.
Omit the directory to inspect the committed scores alone.

The same run's `conformance-ci-determinism` artifact records each translation
under three hash seeds. The inputs include repository examples, demos, test
fixtures, conformance cases and fuzz seeds. The tracker groups unstable
output, changing diagnostics and changes between success and failure by
target. Repeated crashes share one report per exception and raising function.
Stable typed refusals and deliberate parser rejections are expected. Two
surviving seeds can reveal a difference after a worker fails. Closing an
earlier report requires a result for every affected translation under the
same seeds.

To preview just those issues locally, run

```bash
mkdir -p measured/conformance
python -m tests.conformance.determinism --seeds 0,1,4242 --backends all --report measured/conformance/determinism.json
python -m tools.tracker file --conformance measured/conformance --show determinism/
```

The daily tracker also reads the latest open-source porting demo reports
from a push to `main` or a manual run. To inspect the native checks, run
`python -m tools.tracker file --demo measured/demo --show demo/` against the
collected artifacts. Missing or rejected outputs share one report per
backend. Each file needs a successful native check before its report can
close. The full project checks share one report for translation errors,
validation failures, invalid generated CrossGL and stale output references.
A full successful rerun of each affected case resolves that report.
A different revision can supply evidence only if the translator,
demo files, workflow and project configuration have matching Git objects.

For a compiler rejection in the translation matrix, a new publication can
include the native probe and a SHA-256 digest of the rejected output. Each
cell keeps up to two probes of at most 8 KiB each. The read-only collector
retranslates up to four older probes in isolated workers. It stops starting
workers after a minute. A changed output defers that diagnostic until the
compiler runs again. It cannot close or modify an existing matrix issue.
Unchanged outputs, unavailable workers and older publications without probes
keep their original evidence. To preview a collected comparison, pass
`--matrix-replay measured/matrix-replay.json` alongside `--coverage` and set
`GITHUB_SHA` to the checkout used by the collector.

If a source is missing or unreadable, CI warns and skips that source.
An issue covering several inputs keeps earlier failures until a run measures
them again. The remaining sources can still report new problems. The
`tools.tracker file` command fails on malformed inputs by default. CI passes
`--allow-partial` to process the independent sources together. Pull requests
run a read-only preview.

The same workers record the input size, SHA-256 digest and CPU milliseconds
for each stable translation in `translation-times.json`. A crash or unstable
result cannot clear a timing report. Timing excludes time descheduled on a shared runner
or spent waiting for external formatters. A fixture needs at least ten CPU
seconds under every seed to be reported. Resolving it requires every seed
to be below that limit. A missing measurement or a single slow seed cannot
resolve it. The tracker groups findings by input language under
`fixture-latency/`, preserving the original path, byte count and slow targets.
Add `--timings measured/conformance/translation-times.json` to the command
above and use `--show fixture-latency/` to preview these issues.

The corpus tracker groups slow translations and timeouts by source language
under `latency/`. It also checks whether the same typed refusal for one
pinned input consumes more than ten CPU seconds across at least three
feasible targets. The fastest CPU sample times the number of affected
targets must exceed the limit. A single slow run cannot trigger this check.
Reports link to the existing refusal when available. The comparison uses
the translator's `cpuSeconds` in `results.jsonl` and excludes checker time.
An incomplete rerun or a missing clock reading cannot clear an earlier
finding. No additional corpus run is needed.

### Previously supported fixture routes

`tests/conformance/fixture-support.jsonl` records the source SHA-256 and
targets that have produced output for each supported repository shader.
When a source includes local headers, a second digest identifies the
checked-in files reached through quoted includes. Missing, unresolved or
out-of-tree headers cannot establish a regression or resolve an earlier one.
The tracker reports a typed refusal only when the measured bytes match both
the baseline and the current checkout, and every main-branch seed agrees.
Existing refusals and changed fixtures cannot produce a regression issue.
An unstable result or crash is handled separately and cannot resolve one.

To review a full, downloaded `conformance-ci-determinism` artifact and
record newly supported routes, use

```bash
python -m tools.tracker file --conformance measured/conformance --show fixture-refusal/
python -m tools.tracker.fixtures measured/conformance/conformance-ci-determinism --update
git diff -- tests/conformance/fixture-support.jsonl
```

The refresh reads the existing results. It requires all current sources,
targets and main-branch seeds. An incomplete report, crash or unstable
translation leaves the file alone.
Review and commit the updated baseline alongside the relevant change.
It keeps one row per path and retains every previous success for unchanged
source bytes, even when the current translation refuses the input.

On main, the Linux conformance job also compiles the HLSL and GLSL
sources of the OpenCL SDK reduction and checks both generated OpenCL C
shaders with Clang 18. The tracker matches the saved shaders against the
three hash seeds and checks the original compiler records and binaries
in `conformance-ci-opencl/fixtures`. The two paths share the
`fixture-compiler/opencl` issue and have separate diagnostics. Closing it
requires both shaders to compile on the current revision. These checks
measure compilation only and leave device scores unchanged.

To reproduce the compiler checks with the Linux conformance toolchain, run

```bash
PYTHONHASHSEED=0 python -m tests.conformance.fixture_compilers "$(mktemp -d)/fixtures"
```

## Platforms

| Workload | Ubuntu | Windows | macOS |
| --- | --- | --- | --- |
| Backend and translator tests | Python 3.12, 3.13, 3.14 and 3.15, with 3.11 in the complete suite (pull requests: 3.11 in the complete suite and 3.15) | Python 3.13 | Python 3.13 |
| Example tests | Python 3.11 through 3.15 (pull requests: 3.11 and 3.15) | Python 3.13 | Python 3.13 |
| Complete core and demo unit suite | Required | Covered by focused platform jobs | Covered by focused platform jobs |
| Complete DirectX demo corpus compilation | Pinned Linux DXC | Native execution | Not required |
| Direct3D execution and host integration | Not applicable | Required WARP and dispatch checks | Not applicable |
| OpenGL execution and host integration | Required Mesa/EGL checks | Platform-specific controls | Platform-specific controls |
| Metal compilation, reference and host integration | Not available | Not available | Required native checks |

Python-version compatibility is tested fully on Ubuntu only; Windows and macOS
run every backend and translator test once. The macOS translator, backend and
portable-host jobs use the `xcode-27` image with Xcode 27.1, because
acquire/release atomic fences need Metal 4.1.

## Runners

Public-repository runners have 4 vCPUs on Linux and Windows and 3 on macOS,
and the test jobs size `pytest-xdist` to match. Jobs that install with pip
cache their downloads. Every job has a timeout, and every workflow declares
least-privilege permissions.

A new push cancels the superseded pull-request runs of the test workflows.
Coverage and the porting demo queue pushes to `main` behind the run in
progress. A newer push replaces the one still waiting, so a burst of merges
measures and publishes only the newest commit.

The MLX workflow queues each job and matrix leg separately by event and ref.
For example, on `main` a push can replace another waiting push, while a
scheduled sweep and a manual run each keep their own place. Active legs
finish even when another run joins the queue. Cancel superseded MLX runs by
hand.

Suites that take many minutes on macOS or Windows belong in the merge-queue,
nightly or dispatch tier rather than on every push.

## Running checks locally

```bash
pytest tests/test_translator tests/test_backend -n auto -q   # what most changes need
pytest -n auto -q                                            # the full suite
pre-commit run --all-files                                   # formatting, actionlint, workflow guards
python -m tools.coverage run --backend glsl                  # coverage for one backend
```

Tests that need glslang, DXC, SPIRV-Tools or the Metal toolchain are skipped
when the tool is not installed, and coverage reports a backend whose validator
is missing as untested. Metal checks need macOS with Xcode.
DXC and Mesa failures can be reproduced in Docker on Linux.

Scheduled and manually dispatched Linux coverage runs check OpenGL and
Vulkan resource readbacks after uploading the measurements. The checks
include intentionally changed texels, shadow references, counter operations,
image sample counts and texture layers. For OpenGL and Vulkan single-texel writes,
one invocation writes a float, uint or normalized texel. The host compares
the whole image or texel buffer, including every untouched texel.
With Mesa, glslang, SPIRV-Tools,
DXC and naga installed,
set `CROSSTL_CONFORMANCE_MESA=host` and `CROSSTL_CONFORMANCE_NATIVE=1`
and run the `tools.pytest_required` command in the Mesa readback step of
`coverage.yml`. A missing device or skipped comparison fails that step.

The next step compares seven OpenCL C sampler probes on PoCL with their
translations on lavapipe. It also needs the pinned PyOpenCL and PoCL
packages, CPU image support, slangc and rust-gpu. Run the same required-test
wrapper with `tests/conformance/test_opencl_sampling.py`. These checks
compare the native pixels directly and leave matrix scores unchanged.

`tests/test_ci_workflows.py` checks that actions are pinned to release tags,
that each gating workflow ends in one `result` job and runs in the merge
queue, that every job has a timeout and that permissions stay least-privilege.
A change to the tiers updates this file in the same pull request.
