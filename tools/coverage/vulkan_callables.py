"""Validate one selected ray tracing stage against the fixed Vulkan stages."""

import struct
from functools import partial

from . import lowering, rustgpu, validators, vulkan_hits, vulkan_misses, vulkan_payloads

NAME = "ray-callable-data"
LANGUAGES = ("glsl", "hlsl", "slang", "spirv")
GROUP = "StorageClass.CallableDataKHR OpExecuteCallableKHR"

# Inspect the numeric disassembly of the actual, spirv-val-checked module.
# DXC can lower RWByteAddressBuffer.Store(0, ...) to a shift by two.
_WORDS = (("OpTypeFloat", ["32"]), ("OpTypeInt", ["32", "0"]))


def _index(key, definitions, depth=0):
    from tests.conformance.interface import InterfaceChanged

    op, args = definitions[key]
    kind, width = definitions[args[0]]
    if kind == "OpTypeInt" and width[0] == "32":
        if op == "OpConstant":
            return int(args[1])
        if depth < 2:
            if op == "OpBitcast":
                return _index(args[1], definitions, depth + 1)
            if op == "OpShiftRightLogical":
                value = _index(args[1], definitions, depth + 1)
                shift = _index(args[2], definitions, depth + 1)
                if value >= 0 and 0 <= shift < 32:
                    return value >> shift
    raise InterfaceChanged("Expected a constant 32-bit ray shader index")


def _access(args, definitions, array):
    from tests.conformance.interface import InterfaceChanged

    kind = definitions[definitions[args[1]][1][0]][1][1]
    for value in args[2:]:
        index = _index(value, definitions)
        op, fields = definitions[kind]
        if op == "OpTypeStruct" and len(fields) == 1 and index == 0:
            kind = fields[0]
        elif op == "OpTypeVector" and 0 <= index < int(fields[1]):
            kind = fields[0]
        elif kind == array and 0 <= index < 8:
            kind = fields[0]
        else:
            raise InterfaceChanged("Ray caller address outside the bound fixture")


def entry(text, *, rust=False):
    """Require exactly one callable data structure and one guarded result binding."""
    from tests.conformance.interface import InterfaceChanged
    from tests.conformance.vulkan_resources import _definitions

    definitions = _definitions(text)
    lines = [line.split() for line in text.splitlines() if line.strip()]
    entries = [args for args in lines if args[0] == "OpEntryPoint"]
    if len(entries) != 1 or entries[0][1] != "RayGenerationKHR":
        raise InterfaceChanged("Expected a single ray-generation entry")
    _, _, function, name, *slots = entries[0]
    capabilities = {s[1] for s in lines if s[0] == "OpCapability"}
    extensions = {s[1].strip('"') for s in lines if s[0] == "OpExtension"}
    required_caps = (
        {"RayTracingKHR", "VulkanMemoryModel"} if rust else {"RayTracingKHR"}
    )
    model = "Vulkan" if rust else "GLSL450"
    if (
        capabilities - {"Shader"} != required_caps
        or extensions - {"SPV_KHR_storage_buffer_storage_class"}
        != {"SPV_KHR_ray_tracing"}
        or ["OpMemoryModel", "Logical", model] not in lines
    ):
        raise InterfaceChanged("Unsupported ray tracing capabilities or memory model")

    variables = {}
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] in ("Function", "Private"):
            continue
        pointer, storage = args[:2]
        if (
            storage not in ("StorageBuffer", "CallableDataKHR")
            or storage in variables
            or key not in slots
        ):
            raise InterfaceChanged("Unexpected ray shader resource")
        _, structure = definitions[pointer][1]
        kind, fields = definitions[structure]
        if kind != "OpTypeStruct" or len(fields) != 1:
            raise InterfaceChanged("Expected single-member ray shader structures")
        variables[storage] = (key, structure, fields[0])
    if len(variables) != 2:
        raise InterfaceChanged("Missing ray shader resource")
    payload, structure, color = variables["CallableDataKHR"]
    op, args = definitions[color]
    if op != "OpTypeVector" or args[1] != "4" or definitions[args[0]] != _WORDS[0]:
        raise InterfaceChanged("Expected four binary32 caller components")
    result, block, array = variables["StorageBuffer"]
    op, args = definitions[array]
    if op != "OpTypeRuntimeArray" or definitions[args[0]] not in _WORDS:
        raise InterfaceChanged("Expected a result array of 32-bit words")
    required = {
        ("OpDecorate", result, "DescriptorSet", "0"),
        ("OpDecorate", result, "Binding", "0"),
        ("OpDecorate", block, "Block"),
        ("OpMemberDecorate", block, "0", "Offset", "0"),
        ("OpDecorate", array, "ArrayStride", "4"),
    }
    decorations = {
        tuple(s) for s in lines if s[0] in ("OpDecorate", "OpMemberDecorate")
    }
    # Slang also records a four-byte stride on its storage pointer.
    extras = decorations - {("OpDecorate", payload, "Location", "0")} - required
    if not required <= decorations or any(
        item[2:] != ("ArrayStride", "4") or definitions[item[1]][0] != "OpTypePointer"
        for item in extras
    ):
        raise InterfaceChanged("Unexpected ray shader binding, offset or stride")
    if rust:
        lines = _rust_body(lines, definitions, result)
    _check_body(lines, definitions, function, array, payload, structure, color)
    return name.strip('"')


def _rust_body(lines, definitions, result):
    """Prove the in-bounds arm of rust-gpu's slice check in the eight-word buffer.

    This only selects instructions for the straight-line safety check. The
    submitted module, including the conditional and early return, is intact.
    """
    from tests.conformance.interface import InterfaceChanged

    length = [
        key
        for key, (op, args) in definitions.items()
        if op == "OpArrayLength" and args[1:] == [result, "0"]
    ]
    tests = [i for i, line in enumerate(lines) if line[2:3] == ["OpULessThan"]]
    if len(length) != 1 or len(tests) != 1:
        raise InterfaceChanged("Expected one checked Rust output slice")
    start = tests[0]
    cond, _, _, _, offset, limit = lines[start]
    jump = lines[start + 1 : start + 8]
    if (
        limit != length[0]
        or not 0 <= _index(offset, definitions) < 8
        or len(jump) != 7
        or jump != [
            ["OpSelectionMerge", jump[6][0], "None"],
            ["OpBranchConditional", cond, jump[2][0], jump[4][0]],
            [jump[2][0], "=", "OpLabel"],
            ["OpBranch", jump[6][0]],
            [jump[4][0], "=", "OpLabel"],
            ["OpReturn"],
            [jump[6][0], "=", "OpLabel"],
        ]
    ):
        raise InterfaceChanged("Unproven Rust output slice guard")
    return [
        line
        for i, line in enumerate(lines)
        if line[0] != length[0] and not start <= i < start + 8
    ]


def _check_body(lines, definitions, function, array, payload, structure, color):
    """Bound the callable table and every caller access before submission."""
    from tests.conformance.interface import InterfaceChanged

    # DXC emits a parameterless wrapper. Reject additional bodies and any
    # call that could make initialization depend on function layout.
    functions = [key for key, (op, _) in definitions.items() if op == "OpFunction"]
    calls = [args for op, args in definitions.values() if op == "OpFunctionCall"]
    if functions != [function] or calls:
        if (
            len(calls) != 1
            or len(calls[0]) != 2
            or functions != [function, calls[0][1]]
        ):
            raise InterfaceChanged("Unexpected ray generation helper")
        start = next(i for i, line in enumerate(lines) if line[0] == function) + 2
        # Some DXC wrappers initialize a private global to its null value
        # before entering the body that contains all other instructions.
        setup = lines[start]
        if (
            setup[0] == "OpStore"
            and definitions[setup[1]][0] == "OpVariable"
            and definitions[setup[1]][1][1] == "Private"
            and definitions[setup[2]][0] == "OpConstantNull"
        ):
            start += 1
        ops = [
            line[2] if line[0].startswith("%") else line[0]
            for line in lines[start : start + 3]
        ]
        if ops != ["OpFunctionCall", "OpReturn", "OpFunctionEnd"]:
            raise InterfaceChanged("Unexpected ray generation wrapper")

    # The supported sources write a complete vec4 or a complete structure
    # before reading it or passing it to the callable. Follow local copies
    # through the direct loads and stores emitted by the front ends.
    bases = {}
    initialized = set()
    for line in lines:
        if line[0].startswith(";"):
            continue
        result = line[0] if line[0].startswith("%") else ""
        op, *args = line[2:] if result else line
        if op == "OpVariable":
            bases[result] = result
        elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
            _access(args, definitions, array)
            bases[result] = bases[args[1]]
        elif op == "OpShiftRightLogical":
            _index(result, definitions)
        elif op in ("OpLoad", "OpStore") and len(args) != 2:
            raise InterfaceChanged("Unexpected ray shader memory operands")
        elif op == "OpStore":
            if definitions[args[1]][1][0] in (color, structure):
                initialized.add(bases[args[0]])
        elif op == "OpLoad":
            if bases[args[1]] not in initialized:
                raise InterfaceChanged("Caller reads data before a complete assignment")
        elif op == "OpExecuteCallableKHR":
            if args[1] != payload or _index(args[0], definitions) != 0:
                raise InterfaceChanged("Only callable table index zero is bound")
            if payload not in initialized:
                raise InterfaceChanged("Expected a fully initialized callable argument")
        elif not op.startswith(("OpType", "OpConstant")) and op not in _ALLOWED:
            raise InterfaceChanged(f"Unsupported callable shader operation {op}")


_ALLOWED = frozenset("""
OpCapability OpExtension OpMemoryModel OpEntryPoint OpSource OpSourceExtension OpExtInstImport
OpName OpMemberName OpDecorate OpMemberDecorate OpFunction OpFunctionEnd OpLabel
OpFunctionCall OpCompositeConstruct OpCompositeExtract
OpBitcast OpReturn
""".split())

# Both replies are exactly representable and each component is distinct.
_SEEDS = (9.25, -5.0)
# All closest-hit queries use the procedural hit group.
_LAUNCH_STAGE = {
    "plain-miss": "miss",
    "callee": "callable",
    **dict.fromkeys(vulkan_hits.QUERIES.values(), "attributes"),
}


def _failure(reason):
    return dict(outcome="unavailable", message=reason)


def _compile(
    folder, language, source, lower, profile="", *, stage="callable", scene_first=False
):
    from tests.conformance import validators as checks

    if language == "rust":
        return _rust_module(folder, source, profile, stage, scene_first)
    if stage != "callable" and (language not in LANGUAGES or profile):
        return None, _failure(f"Unsupported {stage} shader profile")
    if language == "glsl" and source != lowering.vulkan_glsl(source):
        return None, _failure("The ray tracing shader needs a Vulkan source rewrite")
    if stage == "payload" and vulkan_payloads.separate_registers(language, source):
        text, reason = lower(language, source, "", "ray-generation", shift_scene=True)
    else:
        target = {
            "miss": "miss",
            "plain-miss": "miss",
            "callee": "callable",
            **vulkan_hits.STAGES,
        }.get(stage, "ray-generation")
        text, reason = lower(language, source, "", target)
    if not text:
        return None, _failure(reason)
    # Validate every stage against Vulkan 1.2. Ray tracing requires SPIR-V 1.4.
    if validators.spirv_environment([text]) != validators.SPIRV_1_4_ENVIRONMENT:
        return None, _failure("The ray tracing probe needs a Vulkan 1.2 module")
    folder.mkdir()
    name = (
        stage
        if stage in vulkan_hits.STAGES or stage in ("miss", "callee")
        else "caller"
    )
    assembly = folder / f"{name}.spvasm"
    binary = folder / f"{name}.spv"
    assembly.write_text(text)
    results, _ = checks.validate(
        assembly, "spirv", binary, "main", environment=validators.SPIRV_1_4_ENVIRONMENT
    )
    if results[-1].status != "accepted":
        status = results[-1].status
        return None, dict(
            outcome="invalid" if status == "rejected" else status,
            validation=[item.to_json() for item in results],
        )
    return _inspect(binary, rust=False, stage=stage, scene_first=scene_first)


def _rust_module(folder, source, profile, stage, scene_first):
    profiles = {
        "callable": rustgpu.CALLABLE_CORE,
        "payload": rustgpu.PAYLOAD_CORE,
        "report": rustgpu.REPORT_CORE,
        "attributes": rustgpu.ATTRIBUTES_CORE,
        "any": rustgpu.ANY_HIT_CORE,
        "closest": rustgpu.CLOSEST_HIT_CORE,
        "plain-miss": rustgpu.MISS_CORE,
        "callee": rustgpu.CALLEE_CORE,
    }
    if (
        stage not in profiles
        or profile != profiles[stage]
        or source != validators.host_sized_rust(source)
    ):
        return None, _failure("Expected an unchanged Vulkan 1.2 Rust ray shader")
    if not lowering.can_lower("rust"):
        return None, _failure("The Rust compiler or spirv-dis is unavailable")
    folder.mkdir()
    (folder / "probe.rs").write_text(source)
    # compile_rust validates the compiler output directly for Vulkan 1.2.
    # Retain that binary with its complete entry interface and Vulkan memory model.
    binary = folder / "probe.spv"
    result = validators.compile_rust(
        rustgpu.RAY_STAGES[profile],
        profile,
        ["probe.rs", "--out-dir", "."],
        str(folder),
    )
    if not result.accepted or not binary.is_file():
        return None, _failure(
            f"Cannot compile or validate the Rust ray shader\n{result.log[:400]}"
        )
    return _inspect(binary, rust=True, stage=stage, scene_first=scene_first)


def _inspect(binary, *, rust, stage="callable", scene_first=False):
    from tests.conformance.interface import InterfaceChanged

    folder = binary.parent
    module = folder / "checked.spvasm"
    command = validators.command("spirv-dis")
    if not command:
        return None, _failure("Ray verification requires spirv-dis")
    report = validators.run([*command, "--raw-id", binary, "-o", module], str(folder))
    if not report.accepted or not module.is_file():
        return None, _failure(f"Cannot inspect the ray shader\n{report.log[:400]}")
    try:
        text = module.read_text()
        if stage in vulkan_hits.STAGES or stage in ("plain-miss", "callee"):
            return (binary, vulkan_hits.entry(text, stage, rust=rust)), {}
        if stage == "payload":
            symbol, query = vulkan_payloads.entry(
                text, scene_first=scene_first, rust=rust
            )
            return (binary, symbol, query), {}
        symbol = (
            vulkan_misses.entry(text) if stage == "miss" else entry(text, rust=rust)
        )
    except InterfaceChanged as error:
        return None, _failure(str(error))
    except (IndexError, KeyError, TypeError, ValueError):
        return None, _failure("Unrecognized ray shader disassembly")
    return (binary, symbol), {}


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def expected(seed):
    """Guarded result, then call counter, launch coordinates, arguments, reply and log guards."""
    return (
        seed,
        *range(0x4E880001, 0x4E880008),
        seed,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        seed,
        _word(-12.5),
        _word(6.75),
        _word(2.5),
        *range(0x3C880010, 0x3C880022),
    )


def _callee_reply(seed):
    # The callee has no descriptors. Only the ray generator can write
    # the result. The complete callable audit buffer must remain untouched.
    alpha = {_word(9.25): -19.0, _word(-5.0): 4.875}[seed]
    return (
        _word(1),
        0,
        0,
        _word(1),
        seed,
        _word(alpha),
        *range(0x4E880006, 0x4E880008),
        seed,
        0,
        *range(0x3C880002, 0x3C880022),
    )


def _readback(runtime, launches, records, *, stage="callable"):
    """A discrepancy is only a measurement after both replies from the same device."""
    import numpy as np

    audit_name = _LAUNCH_STAGE.get(stage, stage)
    output_words = 12 if audit_name == "miss" or stage in vulkan_hits.STAGES else 8
    if stage in vulkan_hits.STAGES:
        oracle = partial(vulkan_hits.expected, stage)
    else:
        oracle = {
            "callable": expected,
            "callee": _callee_reply,
            "miss": vulkan_misses.expected,
            "plain-miss": lambda seed: vulkan_misses.expected(seed, plain=True),
            "payload": vulkan_payloads.expected,
        }[stage]
    size = output_words + 34
    if (
        tuple(seed for seed, _ in launches) != tuple(map(_word, _SEEDS))
        or len({job for _, job in launches}) != 2
    ):
        return None, _failure(f"Expected two independent {stage} launches")
    identity = None
    observed = []
    wanted = []
    for seed, job in launches:
        record = records.get(job)
        if not record:
            return None, _failure(f"Missing execution of a {stage} probe")
        if not record.get("status"):
            return None, _failure(f"Incomplete {stage} status")
        if record["status"] != "executed":
            return None, dict(outcome=record["status"], execution=record)
        if (
            record.get("runtime") != runtime.id
            or not record.get("device")
            or runtime.expect not in record["device"]
            or not record.get("api")
        ):
            return None, _failure(f"Wrong Vulkan device for {stage} launch")
        device = (record["device"], record.get("api"))
        if identity is not None and identity != device:
            return None, _failure(
                f"{stage.title()} replies came from different devices"
            )
        identity = device
        output = job.parent / "caller.bin"
        audit = job.parent / f"{audit_name}.bin"
        if not output.is_file() or not audit.is_file():
            return None, _failure(f"Missing caller result or {stage} trace")
        data = output.read_bytes()
        trace = audit.read_bytes()
        if (len(data), len(trace)) != (output_words * 4, 136):
            return None, _failure(f"Incomplete caller result or {stage} trace")
        observed.extend(struct.unpack(f"<{size}I", data + trace))
        wanted.extend(oracle(seed))

    for i, (expected_word, actual) in enumerate(zip(wanted, observed, strict=True)):
        if actual != expected_word:
            launch, offset = divmod(i, size)
            buffer = (
                f"caller word {offset}"
                if offset < output_words
                else f"{stage} trace word {offset-output_words}"
            )
            reason = f"Reply {_SEEDS[launch]}, {buffer} expected 0x{expected_word:08x}, got 0x{actual:08x}"
            return None, dict(
                outcome="diverged",
                execution=records[launches[launch][1]],
                numericalMatch=False,
                comparison={"reason": reason},
                message=reason,
            )
    return np.asarray(observed, dtype="<u4"), dict(
        outcome="preserved", execution=record
    )


def _fixtures(root, stage, fixture):
    from tests.conformance import vulkan_callable, vulkan_hit, vulkan_miss

    def hits(callers, intersection, miss=vulkan_hit.MISS):
        return [
            *(("rgen", source) for source in callers),
            ("rmiss", miss),
            ("rint", intersection),
        ]

    sources = {
        **dict.fromkeys(
            vulkan_hits.DISTANCES,
            hits(vulkan_hit.DISTANCE_CALLERS, vulkan_hit.DISTANCE_INTERSECTION),
        ),
        **{
            key: hits(vulkan_hit.VECTOR_CALLERS, observer)
            for key, observer in vulkan_hit.VECTOR_INTERSECTIONS.items()
        },
        **dict.fromkeys(
            vulkan_hits.GRIDS,
            hits(
                vulkan_hit.GRID_CALLERS, vulkan_hit.INTERSECTION, vulkan_hit.GRID_MISS
            ),
        ),
        **{
            entry: [
                *(("rgen", source) for source in vulkan_hit.TRIANGLE_CALLERS),
                ("rmiss", vulkan_hit.MISS),
                (suffix, vulkan_hit.TRIANGLE_OBSERVER),
            ]
            for entry, suffix in (("any", "rchit"), ("closest", "rahit"))
        },
        "flags": hits(vulkan_hit.FLAG_CALLERS, vulkan_hit.FLAG_INTERSECTION),
        **dict.fromkeys(
            vulkan_hits.INDICES,
            hits((vulkan_hit.CALLER,), vulkan_hit.INDEX_INTERSECTION),
        ),
        "callable": [("rcall", vulkan_callable.SHADER)],
        "callee": [("rgen", source) for source in vulkan_callable.CALLERS],
        "miss": [("rgen", vulkan_miss.CALLER)],
        "plain-miss": [("rgen", vulkan_miss.PLAIN_CALLER)],
        "payload": [("rmiss", vulkan_miss.OBSERVER)],
        "report": [
            ("rgen", vulkan_hit.CALLER),
            ("rmiss", vulkan_hit.MISS),
            ("rchit", vulkan_hit.CLOSEST),
        ],
        "attributes": [
            ("rgen", vulkan_hit.CALLER),
            ("rmiss", vulkan_hit.MISS),
            ("rint", vulkan_hit.INTERSECTION),
        ],
        "kind": [
            ("rgen", vulkan_hit.CALLER),
            ("rmiss", vulkan_hit.MISS),
            ("rint", vulkan_hit.KIND_INTERSECTION),
        ],
    }[stage]
    fixed = []
    for index, (suffix, shader) in enumerate(sources):
        # A fixture can have two caller modules, one per seed.
        name = f"caller-{index}" if suffix == "rgen" else f"observer-{suffix}"
        module, reason = fixture(
            root / f"{name}.{suffix}",
            shader,
            environment=validators.SPIRV_1_4_ENVIRONMENT,
        )
        if not module:
            return None, reason
        fixed.append(module)
    return fixed, ""


def _launch(directory, runtime, fixed, module, stage, seed, rust, scene_first):
    from tests.conformance import vulkan_callable, vulkan_hit, vulkan_miss

    binary, symbol, *options = module
    if stage in vulkan_hits.STAGES:
        if (
            stage == "flags"
            or stage in vulkan_hits.DISTANCES
            or stage in vulkan_hits.VECTORS
            or stage in vulkan_hits.GRIDS
            or stage in vulkan_hits.TRIANGLES
        ):
            first, second, miss, observer = fixed
            caller = first if seed == _word(_SEEDS[0]) else second
        else:
            caller, miss, observer = fixed
        candidate, closest = (
            (binary, observer) if stage in ("report", "any") else (observer, binary)
        )
        return vulkan_hit.launch(
            directory,
            runtime,
            caller,
            miss,
            candidate,
            closest,
            symbol,
            seed,
            stage=_LAUNCH_STAGE.get(stage, stage),
            reflected=stage in vulkan_hits.OBJECT_VECTORS,
            indexed=stage in vulkan_hits.INDICES,
            grid=stage in vulkan_hits.GRIDS,
            vulkan_memory_model=rust,
        )

    if stage == "callee":
        first, second = fixed
        caller = first if seed == _word(_SEEDS[0]) else second
        return vulkan_callable.stage(
            directory,
            runtime,
            caller,
            symbol,
            binary,
            seed,
            callee_entry=True,
            vulkan_memory_model=rust,
        )

    (observer,) = fixed
    if stage == "payload":
        (query,) = options
        return vulkan_miss.payload(
            directory,
            runtime,
            binary,
            symbol,
            observer,
            seed,
            vulkan_memory_model=rust,
            scene_first=scene_first,
            ray_query=query,
        )
    if stage in ("miss", "plain-miss"):
        return vulkan_miss.stage(
            directory, runtime, observer, symbol, binary, seed, vulkan_memory_model=rust
        )
    return vulkan_callable.stage(
        directory, runtime, binary, symbol, observer, seed, vulkan_memory_model=rust
    )


def run(items, runtime, device, root, lower, fixture, *, stage="callable"):
    """Reuse immutable compiled modules only. Each launch gets two fresh buffers."""
    from tests.conformance import runtimes

    root.mkdir()
    fixed, reason = _fixtures(root, stage, fixture)
    modules, records, launches, outputs = {}, {}, {}, {}
    for index, row in items:
        native = row.feature.language
        for part, (side, language) in enumerate(
            (("native", native), ("translated", row.into or native))
        ):
            label = f"{index:05d}-{side}"
            if not fixed:
                records[label] = _failure(reason)
                continue
            if not row.sources or len(row.sources) != 2 or not all(row.sources):
                records[label] = _failure("Missing one of the ray tracing sources")
                continue
            profile = row.partner_target if part and row.into else row.feature.target
            scene_first = stage == "payload" and vulkan_payloads.scene_first(row, part)
            key = (language, row.sources[part], profile, scene_first)
            if key not in modules:
                modules[key] = _compile(
                    root / label,
                    language,
                    row.sources[part],
                    lower,
                    profile,
                    stage=stage,
                    scene_first=scene_first,
                )
            module, failure = modules[key]
            if not module:
                records[label] = failure
                continue
            launches[label] = [
                (
                    seed,
                    _launch(
                        root / f"{label}-{seed:08x}",
                        runtime,
                        fixed,
                        module,
                        stage,
                        seed,
                        language == "rust",
                        scene_first,
                    ),
                )
                for seed in map(_word, _SEEDS)
            ]
    if launches:
        jobs = [job for pair in launches.values() for _, job in pair]
        results = runtimes.execute(device, jobs, root)
        responses = dict(zip(jobs, results)) if len(results) == len(jobs) else {}
        for label, pair in launches.items():
            outputs[label], records[label] = _readback(
                runtime, pair, responses, stage=stage
            )

    found = {}
    for index, _ in items:
        original = records[f"{index:05d}-native"]
        target = records[f"{index:05d}-translated"]
        if (
            original["outcome"] == "preserved"
            and target["outcome"] in ("preserved", "diverged")
            and any(
                original["execution"].get(key) != target["execution"].get(key)
                for key in ("device", "api")
            )
        ):
            target = _failure(
                "The ray programs ran on different Vulkan devices"
                if stage in ("miss", "plain-miss", "callee")
                or stage in vulkan_hits.STAGES
                else "The ray callers ran on different Vulkan devices"
            )
        found[index] = (
            {"runtime": runtime.id, **original},
            {"runtime": runtime.id, **target},
            outputs,
        )
    return found
