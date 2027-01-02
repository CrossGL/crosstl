"""Translate, validate and execute conformance cases on every selected runtime without conflating outcomes.

Each cell is (case, target, route, compile configuration, runtime). Translation and validation happen once per
(case, target, route, configuration); execution then happens on every runtime selected for the target, batched
per runtime so container runtimes start once. Outcomes:

- ``refused``: the translator raised a typed diagnostic; ``translator-error``: it failed without one;
- ``invalid``: the target's native checker rejected the artifact; ``driver-rejected``: the runtime's own compiler
  or pipeline creation rejected an artifact the checker accepted; ``interface-changed``: the artifact no longer
  exposes its source's storage-buffer interface, or the constants block its case gives the host;
- ``preserved`` / ``diverged``: the execution matched or contradicted the source-rule oracle; ``observed``: the
  source rule leaves the result undefined, so the result is recorded without an obligation;
- ``memory-corruption``: the kernel wrote an input buffer or past the end of the output buffer;
- ``compiled-only``, ``unavailable``, ``timeout``, ``runtime-error``, ``harness-error``: no execution evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import opencl, wgsl
from .cases import BY_ID, CANARY, CASES, compare
from .interface import InterfaceChanged, interface
from .native import buffer_files
from .process import run
from .runtimes import REPOSITORY, RUNTIMES, execute, provision
from .toolchains import profile
from .validators import BINARIES, CONFIGS, ENVIRONMENTS, HLSL_PROFILE, TARGETS, validate

GUARD_WORDS = 32
# Supplemental compiler checks stay outside the default runtime matrix and device scoreboards.
TRANSLATIONS = {**TARGETS, "wgsl": ".wgsl", "opencl": ".cl"}
CHECKERS = {"wgsl": (wgsl, wgsl.AGGREGATES), "opencl": (opencl, opencl.HALF_CASES)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def input_digest(buffers):
    """Preserve the order and boundaries of the buffers supplied to a launch."""
    if len(buffers) == 1:
        return digest(buffers[0].tobytes())
    return digest(json.dumps([digest(data.tobytes()) for data in buffers]).encode())


def compile_only_runtime():
    return f"compile-only@{platform.system().lower()}"


def isolated(job, path, timeout):
    path.write_text(json.dumps(job, indent=2) + "\n")
    process = run(
        [sys.executable, "-m", "tests.conformance.worker", path], timeout=timeout
    )
    result_path = path.with_suffix(".result.json")
    if process.status != "accepted" or not result_path.is_file():
        return {
            "status": (
                process.status
                if process.status in {"timeout", "unavailable"}
                else "worker-error"
            ),
            "process": process.to_json(),
        }
    return json.loads(result_path.read_text())


# Source languages whose host, not the kernel, chooses the threadgroup size at dispatch time.
HOST_SIZED_LANGUAGES = frozenset({"metal", "cuda", "hip", "opencl"})


@dataclass
class Cell:
    """One (case, target, route, configuration) after translation and native validation."""

    case: object
    target: str
    config: str
    directory: Path
    base: dict
    outcome: str | None = None
    artifact: Path | None = None
    binary: Path | None = None
    abi: dict = field(default_factory=dict)
    expected_storage: bytes | None = None


def translate(case, target, route, root, *, environment="vulkan1.1"):
    directory = root / case.id / target / route
    directory.mkdir(parents=True, exist_ok=False)
    artifact = directory / ("shader" + TRANSLATIONS[target])
    if route == "reference":
        artifact.write_bytes(case.src.read_bytes())
        return artifact, {"status": "reference"}
    job = dict(
        operation="translate",
        source=str(case.src),
        language=case.lang,
        target=target,
        artifact=str(artifact),
    )
    if target == "spirv":
        job["environment"] = environment
    options = dict(case.source_options)
    if case.lang in HOST_SIZED_LANGUAGES:
        # The harness dispatches the source with case.group threads per threadgroup and says so.
        options["threadgroup_size"] = [case.group, 1, 1]
    if options:
        job["source_options"] = options
    result = isolated(job, directory / "translate.json", 120)
    if options:
        result["sourceOptions"] = options
    return artifact, result


def _resources(abi, reflection):
    """Bind HLSL buffers with the element stride DXC reflected, falling back to the declared scalar type."""
    resources = []
    for resource in abi["resources"]:
        stride = reflection.get("strides", {}).get(resource["name"], resource["stride"])
        if resource["kind"] == "structured" and not stride:
            raise InterfaceChanged(
                f"Unknown structured-buffer stride for {resource['name']}"
            )
        resources.append(dict(resource, stride=stride))
    return resources


def prepare(
    case, target, route, config, artifact, translation, *, environment, profile
):
    directory = artifact.parent / config
    directory.mkdir()
    base = dict(
        case=case.id,
        language=case.lang,
        target=target,
        config=config,
        route=route,
        readings=case.readings,
        rule=case.rule,
        sourceSHA256=digest(case.src.read_bytes()),
        inputSHA256=input_digest(case.input_buffers),
        environment=environment,
        host=platform.system(),
        translation=translation,
    )
    if case.constants is not None:
        base["constantsSHA256"] = digest(case.constants)
    cell = Cell(case, target, config, directory, base)
    if translation["status"] not in {"reference", "translated"}:
        cell.outcome = translation["status"]
        return cell
    base["artifactSHA256"] = digest(artifact.read_bytes())
    if target in CHECKERS:
        checker, _ = CHECKERS[target]
        base["validation"] = checker.validate(artifact)
        cell.outcome = checker.outcome(case.id, base["validation"])
        return cell
    try:
        if case.vulkan_local_size is not None and (
            route != "reference"
            or case.lang != "spirv"
            or target != "spirv"
            or case.address_word
            or case.slang_heap is not None
        ):
            raise InterfaceChanged("A 2D group requires a direct SPIR-V reference")
        if case.slang_heap is not None:
            from .vulkan_heaps import heap_interface

            if target != "spirv" or route != "reference":
                raise InterfaceChanged("Expected the compiler's Slang SPIR-V module")
            abi = heap_interface(artifact, case)
        elif case.address_word:
            from .vulkan_addresses import word_interface

            if (
                target != "spirv"
                or route != "reference"
                or case.threads != 1
                or case.constants is not None
                or case.spec_id_zero is not None
                or case.specialize_group_x
                or case.omitted_input
                or len(case.input_buffers) != 2
                or any(buffer.nbytes < 4 for buffer in case.input_buffers)
            ):
                raise InterfaceChanged(
                    "Expected a one-lane SPIR-V reference with two input buffers"
                )
            abi = word_interface(artifact, case.address_word)
        else:
            if isinstance(case.d3d12_cbv, str) and route != "reference":
                raise InterfaceChanged(
                    "Implicit DXIL bindings require a native HLSL reference"
                )
            if case.d3d12_queue is not None and (
                case.threads != 1 or case.writable_inputs != (1, 2)
            ):
                raise InterfaceChanged(
                    "Expected one HLSL invocation with a writable queue and counter"
                )
            abi = interface(
                artifact,
                target,
                case.group,
                case.constants is not None,
                input_count=len(case.input_buffers),
                slots=case.slots,
                omitted_input=case.omitted_input,
                spec_id_zero=case.spec_id_zero,
                specialize_group_x=case.specialize_group_x,
                d3d12_texture_slot=case.d3d12_texture_slot,
                d3d12_queue=case.d3d12_queue,
                d3d12_cbv=case.d3d12_cbv,
                d3d12_sample_query=case.d3d12_sample_query,
                vulkan_local_size=case.vulkan_local_size,
            )
            if case.vulkan_local_size is not None:
                if (
                    type(case.threads) is not int
                    or case.threads <= 0
                    or case.threads % case.group
                ):
                    raise InterfaceChanged("A 2D dispatch needs whole workgroups")
                abi["dispatch_groups"] = (case.threads // case.group, 1, 1)
                base["localSize"] = list(abi["group"])
                base["dispatchGroups"] = list(abi["dispatch_groups"])
            if case.specialize_group_x and (
                case.threads <= 0 or case.threads % abi["group"][0]
            ):
                raise InterfaceChanged("Specialized dispatch needs whole workgroups")
        if case.writable_inputs and case.threads % abi["group"][0]:
            raise InterfaceChanged(
                "A writable buffer fixture must dispatch whole workgroups"
            )
        if case.sampled_image_seed:
            from . import vulkan_resources

            if target != "spirv":
                raise InterfaceChanged("Sampled image patterns require Vulkan")
            vulkan_resources.seed_sampled_images(
                abi.get("resources", []), case.sampled_image_seed
            )
        if target == "spirv" and case.row_texture_source is not None:
            from . import vulkan_resources

            vulkan_resources.bind_texture_rows(
                abi.get("resources", []),
                case.row_texture_source.read_text(),
                target=case.row_texture_target,
            )
    except InterfaceChanged as error:
        cell.outcome = "harness-error" if route == "reference" else "interface-changed"
        base["message"] = str(error)
        return cell
    if (case.storage_write is not None or case.image_update is not None) and target in (
        "spirv",
        "glsl",
    ):
        from . import vulkan_resources

        try:
            resources = abi.get("resources", [])
            if target == "glsl":
                resources = vulkan_resources.storage_from_glsl(resources)
            if case.image_update is not None:
                cell.expected_storage = vulkan_resources.after_image_update(
                    resources, *case.image_update
                )
            else:
                cell.expected_storage = vulkan_resources.after_store(
                    resources, *case.storage_write, positions=case.storage_positions
                )
        except InterfaceChanged as error:
            cell.outcome = "interface-changed"
            base["message"] = str(error)
            if isinstance(error, vulkan_resources.StorageFormatChanged):
                base["storageFormatMismatch"] = case.storage_write[1]
            return cell
        abi["read_storage"] = True
    binary = directory / ("shader" + BINARIES[target])
    guard = {}
    if case.dxil_barrier is not None:
        if target != "hlsl" or route != "reference":
            cell.outcome = "harness-error"
            base["message"] = "DXIL barrier checks require a direct HLSL reference."
            return cell
        guard["dxil_barrier"] = case.dxil_barrier
    if (
        target == "hlsl"
        and case.d3d12_sample_query is not None
        and case.d3d12_sample_query[0] in {"RWTexture2DMS", "RWTexture2DMSArray"}
        and profile == HLSL_PROFILE
    ):
        # Only the original UAV needs 6.7. DXC's 6.6 rejection names no
        # required profile, so the ordinary diagnostic fallback cannot infer it.
        profile = "cs_6_7"
    validations, reflection = validate(
        artifact,
        target,
        binary,
        abi["entry"],
        config=config,
        environment=environment,
        profile=profile,
        **guard,
    )
    base["validation"] = [item.to_json() for item in validations]
    failed = next((item for item in validations if item.status != "accepted"), None)
    if failed:
        cell.outcome = {"rejected": "invalid"}.get(failed.status, failed.status)
        return cell
    if guard:
        base["dxilBarrier"] = reflection.get("dxilBarrier")
        if base["dxilBarrier"] is not True:
            cell.outcome = "withheld"
            base["message"] = "Cannot verify workgroup synchronization in DXIL."
            return cell
    if "metal_language" in reflection:
        # The driver compiles the artifact under the MSL version the offline check accepted it under.
        abi["metal_language"] = reflection["metal_language"]
    if target == "hlsl":
        try:
            abi["resources"] = _resources(abi, reflection)
            if case.d3d12_sample_query is not None and (
                reflection.get("sampleQuery") != case.d3d12_sample_query
            ):
                raise InterfaceChanged(
                    "Cannot verify the multisample operation in DXIL"
                )
            if case.d3d12_cbv is not None:
                slot, space = (
                    (0, 0) if isinstance(case.d3d12_cbv, str) else case.d3d12_cbv
                )
                register = f"cb{slot}" + (f",space{space}" if space else "")
                if reflection.get("cbvs") != [(register, "1")]:
                    raise InterfaceChanged(
                        f"Expected DXIL to bind b{slot}, space{space}"
                    )
            if case.d3d12_texture_slot is not None and (
                reflection.get("boundedTextureSlot") != case.d3d12_texture_slot
                or any(item["stride"] != 4 for item in abi["resources"])
            ):
                raise InterfaceChanged(
                    "Cannot verify the two-descriptor access in DXIL"
                )
            if queue := abi.get("d3d12_queue"):
                if (
                    any(item["stride"] != 4 for item in abi["resources"])
                    or reflection.get("strides", {}).get(queue["name"], 4) != 4
                ):
                    raise InterfaceChanged(
                        "Expected four-byte HLSL queue probe elements"
                    )
        except InterfaceChanged as error:
            cell.outcome, base["message"] = "harness-error", str(error)
            return cell
    cell.artifact, cell.binary, cell.abi = artifact, binary, abi
    return cell


def stage(cell, runtime):
    """Write the buffers and the execution job of one cell for one runtime."""
    case, directory = cell.case, cell.directory / runtime.id
    directory.mkdir()
    initial = (
        case.out_init.tobytes()
        if case.out_init is not None
        else np.full(
            case.out_count * np.dtype(case.out_dtype).itemsize, 0xA5, dtype=np.uint8
        ).tobytes()
    )
    guard = np.full(GUARD_WORDS, CANARY, dtype=np.uint32).tobytes()
    for filename, data in zip(
        buffer_files(len(case.input_buffers)), case.input_buffers
    ):
        (directory / filename).write_bytes(data.tobytes())
    (directory / "output.bin").write_bytes(initial + guard)
    if case.constants is not None:
        (directory / "constants.bin").write_bytes(case.constants)
    job = dict(
        operation="execute",
        adapter=runtime.adapter,
        runtime=runtime.id,
        expect=runtime.expect,
        artifact=str(cell.artifact),
        binary=str(cell.binary),
        directory=str(directory),
        target=cell.target,
        config=cell.config,
        threads=case.threads,
        **cell.abi,
    )
    path = directory / "execute.json"
    path.write_text(json.dumps(job, indent=2) + "\n")
    return path, len(initial)


def evaluate(cell, job, size, result):
    case, directory = cell.case, job.parent
    if result["status"] != "executed":
        return {"outcome": result["status"], "execution": result}
    output = (directory / "output.bin").read_bytes()
    unchanged, writable = True, []
    files = buffer_files(len(case.input_buffers))
    for index, (filename, data) in enumerate(zip(files, case.input_buffers)):
        current = (directory / filename).read_bytes()
        if index in case.writable_inputs:
            writable.append(current)
            unchanged &= len(current) == data.nbytes
        else:
            unchanged &= current == data.tobytes()
    guard = np.full(GUARD_WORDS, CANARY, dtype=np.uint32).tobytes()
    guarded = len(output) == size + len(guard) and output[size:] == guard
    extra = b"".join(writable)
    matched, detail = compare(case, output[:size] + extra)
    outcome = (
        ("preserved" if matched else "diverged")
        if any(case.readings.values())
        else "observed"
    )
    storage = {}
    if cell.expected_storage is not None and unchanged and guarded:
        path = directory / "storage.bin"
        if not path.is_file():
            return {
                "outcome": "harness-error",
                "execution": result,
                "message": "Storage readback is missing",
            }
        actual = path.read_bytes()
        expected = cell.expected_storage
        storage["storageSHA256"] = digest(actual)
        if actual != expected:
            matched, outcome = False, "diverged"
            first = next(
                (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                min(len(actual), len(expected)),
            )
            storage["message"] = (
                f"Storage resource differs at byte {first}: expected {expected[first:first+4].hex()}, "
                f"read {actual[first:first+4].hex()}"
            )
            # A failed native comparison needs a reason even if the output buffer matched.
            detail = {"reason": storage["message"], **detail}
    if not (unchanged and guarded):
        outcome = "memory-corruption"
    return dict(
        outcome=outcome,
        execution=result,
        numericalMatch=bool(matched),
        comparison=detail,
        inputUnchanged=unchanged,
        outputGuardIntact=guarded,
        outputSHA256=digest(output + extra),
        **({"writableInputs": list(case.writable_inputs)} if writable else {}),
        **storage,
    )


def select_runtimes(spec, targets):
    """Map each target to the (runtime, provision) pairs to execute on; explicit runtimes are mandatory."""
    if spec == "none":
        return {target: [] for target in targets}
    if spec == "available":
        chosen = [runtime for runtime in RUNTIMES.values() if runtime.target in targets]
        chosen = [runtime for runtime in chosen if provision(runtime).available]
    else:
        unknown = set(spec.split(",")) - set(RUNTIMES)
        if unknown:
            raise ValueError(f"Unknown runtimes: {sorted(unknown)}")
        chosen = [RUNTIMES[name] for name in spec.split(",")]
    return {
        target: [
            (runtime, provision(runtime))
            for runtime in chosen
            if runtime.target == target
        ]
        for target in targets
    }


def run_suite(
    cases,
    targets,
    configs,
    selection,
    root,
    *,
    reference=False,
    environment="vulkan1.1",
    profile=HLSL_PROFILE,
):
    """Execute the whole matrix; returns one record per (case, target, route, configuration, runtime)."""
    cells = []
    for case in cases:
        for target in targets:
            route = "reference" if reference else "translated"
            if reference and target != case.lang:
                continue
            artifact, translation = translate(
                case, target, route, root, environment=environment
            )
            for config in configs:
                cells.append(
                    prepare(
                        case,
                        target,
                        route,
                        config,
                        artifact,
                        translation,
                        environment=environment,
                        profile=profile,
                    )
                )
    records, staged = [], {}
    for cell in cells:
        runtimes = selection.get(cell.target, [])
        if not runtimes:
            outcome = cell.outcome or "compiled-only"
            records.append(
                dict(cell.base, runtime=compile_only_runtime(), outcome=outcome)
            )
            continue
        for runtime, provided in runtimes:
            if cell.outcome is not None:
                records.append(
                    dict(cell.base, runtime=runtime.id, outcome=cell.outcome)
                )
            elif not provided.available:
                records.append(
                    dict(
                        cell.base,
                        runtime=runtime.id,
                        outcome="unavailable",
                        message=provided.reason,
                    )
                )
            else:
                job, size = stage(cell, runtime)
                index = len(records)
                records.append(None)
                staged.setdefault(runtime.id, []).append((index, cell, job, size))
    for name, jobs in staged.items():
        results = execute(provision(name), [job for _, _, job, _ in jobs], root)
        for (index, cell, job, size), result in zip(jobs, results):
            try:
                evaluated = evaluate(cell, job, size, result)
            except (
                Exception
            ) as error:  # noqa: BLE001 - a broken comparison is a harness defect of the cell
                evaluated = dict(
                    outcome="harness-error",
                    exception=type(error).__name__,
                    message=str(error),
                )
            records[index] = dict(cell.base, runtime=name, **evaluated)
    return records


def summary(records):
    counts = Counter((record["runtime"], record["outcome"]) for record in records)
    lines = []
    for runtime in sorted({runtime for runtime, _ in counts}):
        parts = ", ".join(
            f"{outcome} {count}"
            for (name, outcome), count in sorted(counts.items())
            if name == runtime
        )
        lines.append(f"{runtime}: {parts}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for artifacts and results",
    )
    parser.add_argument(
        "--cases", help="Comma-separated case identifiers; omitted means every fixture"
    )
    parser.add_argument(
        "--heldout-per-family",
        type=int,
        default=0,
        help="Also generate this many held-out cases per family and language",
    )
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--configs", default="strict")
    parser.add_argument(
        "--runtimes",
        default="available",
        help="'available', 'none', or a comma-separated list that must all be provisioned",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Execute each source on its own language",
    )
    parser.add_argument("--environment", choices=ENVIRONMENTS, default="vulkan1.1")
    parser.add_argument("--hlsl-profile", default=HLSL_PROFILE)
    parser.add_argument(
        "--baseline", type=Path, help="Scoreboard to check the results against"
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Replace the baseline's cells in this run's scope with the new results",
    )
    args = parser.parse_args(argv)
    cases = (
        [BY_ID[name] for name in args.cases.split(",")] if args.cases else list(CASES)
    )
    targets, configs = args.targets.split(","), args.configs.split(",")
    if set(targets) - set(TRANSLATIONS) or set(configs) - set(CONFIGS):
        parser.error("Unknown target or compile configuration")
    supplemental = CHECKERS.keys() & set(targets)
    if supplemental and (
        len(targets) != 1
        or args.runtimes != "none"
        or configs != ["strict"]
        or args.reference
        or args.heldout_per_family
        or args.baseline
        or args.update_baseline
        or args.environment != "vulkan1.1"
        or any(case.id not in CHECKERS[targets[0]][1] for case in cases)
    ):
        parser.error(
            "Supplemental checks require explicit supported cases and --runtimes none, strict translation only"
        )
    selection = select_runtimes(args.runtimes, targets)
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output.resolve()
    if args.heldout_per_family:
        from .heldout import heldout_cases

        cases += heldout_cases(
            root / "heldout-sources", n_per_family=args.heldout_per_family
        )
    provisions = [
        provided.to_json() for pairs in selection.values() for _, provided in pairs
    ]
    (root / "run.json").write_text(
        json.dumps(
            {
                "argv": sys.argv[1:],
                "repository": str(REPOSITORY),
                "profile": profile(),
                "provisions": provisions,
            },
            indent=2,
        )
        + "\n"
    )
    records = run_suite(
        cases,
        targets,
        configs,
        selection,
        root,
        reference=args.reference,
        environment=args.environment,
        profile=args.hlsl_profile,
    )
    with (root / "results.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print(summary(records))
    if supplemental:
        # Like other unscored cases, compiler rejections are findings. Missing checks need attention in CI.
        return int(
            any(row["outcome"] not in {"compiled-only", "invalid"} for row in records)
        )
    if not args.baseline:
        return 0
    from .scoreboard import check, improvements, merge

    runtimes = {runtime.id for pairs in selection.values() for runtime, _ in pairs}
    if any(not pairs for pairs in selection.values()):
        runtimes.add(compile_only_runtime())
    scope = {
        "case": {case.id for case in cases},
        "target": set(targets),
        "config": set(configs),
        "route": {"reference" if args.reference else "translated"},
        "environment": {args.environment},
        "runtime": runtimes,
    }
    baseline = json.loads(args.baseline.read_text()) if args.baseline.is_file() else {}
    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(
            json.dumps(merge(baseline, records, scope), indent=2, sort_keys=True) + "\n"
        )
        print(f"Updated {args.baseline}")
        return 0
    if not baseline:
        print(
            f"No scoreboard at {args.baseline} for profile {profile()}", file=sys.stderr
        )
        return 1
    for message in improvements(baseline, records):
        print(message)
    failures = check(baseline, records, scope=scope)
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
