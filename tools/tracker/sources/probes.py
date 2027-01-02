"""Track missing native evidence separately from wrong translations and typed refusals.

The builder can lack a parameter type, a validator can reject the original probe, or a runtime can fail to
compare two accepted shaders. Keep the same issue across changes in compiler wording and across the two rows that
use a probe. Resolve each item only when a later report actually measures that direction on that runtime.
"""

from __future__ import annotations

import math
import re
import shlex
from array import array
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from tools.coverage import (
    execution,
    gles_atomics,
    gles_counters,
    gles_feedback,
    gles_fences,
    gles_fragment_textures,
    gles_fragments,
    gles_image_functions,
    gles_images,
    gles_opencl_buffers,
    gles_opencl_calls,
    gles_opencl_shared,
    gles_qualifiers,
    gles_samplers,
    gles_shared,
    glsl_fences,
    hlsl_texels,
    ir,
    linking,
    optix,
    pairs,
    rounded_sums,
    rust_matrices,
    scalar_operators,
    storage_probes,
    storage_writes,
    validators,
    vulkan_derivatives,
    webgl_es_functions,
    webgl_math,
    webgl_vectors,
)
from tools.coverage.model import Feature
from tools.coverage.report import (
    execution_verdicts,
    independently_unrun,
    link_verdicts,
    successful_executions,
    timed_out,
)
from tools.coverage.rustgpu import MESH_POINTS_LINES, MESH_PROFILES
from tools.coverage.vulkan_draws import supports as supports_vulkan_draw

from .. import coverage_revisions, text
from ..model import (
    LABEL,
    LIMITATION,
    MARKER,
    Finding,
    Issue,
    Scan,
    items_marker,
    items_of,
    key_of,
    make_key,
)

_RUNTIME = re.compile(r"on ([a-z][a-z0-9-]*), (.+)")
_MISSING = re.compile(r"([\w.+-]+(?: or [\w.+-]+)*) is not installed\b")
# Dialect.type names the missing opaque parameter. Reserved operations, unsupported
# stages and alternative encodings are also untested, without a gap in the builder.
_PARAMETER = re.compile(r"no probe for parameters of type \S[^\r\n]*")
_SCRATCH = re.compile(
    # Strip absolute runner-specific parents only for our generated directories.
    r"(?:(?<![\w./\\-])(?:[A-Za-z]:)?[/\\]{1,2}(?:[^/\\\s<>:\"'|]+[/\\])*)?"
    r"\b(crosstl-coverage(?:-execution|-linking|-verdicts)?)-[a-z0-9_]{8}(?=[/\\])"
)
_EXECUTION_CASE = re.compile(
    r"(\bcrosstl-coverage-execution-[a-z0-9_]{8}[/\\][a-z][a-z0-9-]*[/\\])"
    r"[0-9]+[/\\][0-9]{5,}-(native|translated)(?=[/\\])"
)
_MEASURED = {"supported", "wrong", "refused"}
# A runtime can reject an unsupported native instruction. Only a failed check belongs here.
# Translated shader timeouts and runtime errors require positive native execution evidence.
_EXECUTION = re.compile(
    r"(?:(?:its native probe|the translation) did not run \((?:invalid|harness-error)\)"
    r"|its native probe did not run \((?:timeout|runtime-error)\)"
    r"|the harness recorded no run of .+|.+ writes? no SPIR-V for it"
    r"|the runtime compiles the translation only at a lower version.*)"
)
_TRANSLATED = re.compile(r"the translation did not run \((?:invalid|harness-error)\)")
_INVALID_REFERENCE = re.compile(
    r"on vulkan-lavapipe, its native probe did not run \(invalid\)\nerror: line [1-9][0-9]*: \S"
)
# The Metal host distinguishes offline validation, driver source compilation and
# pipeline creation. Do not infer a checker failure from driver rejection alone.
_METAL_PIPELINE = (
    "on metal-apple, its native probe did not run (driver-rejected)\n"
    'Metal pipeline: Error Domain=CompilerError Code=2 "Compilation failed" '
    "UserInfo={NSLocalizedDescription=Compilation failed}"
)
# A compiler can decline SPIR-V emission for an unsupported feature. Require an explicit
# internal failure or invalid artifact before opening a checker issue from compilation alone.
_INVALID_EMISSION = re.compile(
    r"^(?:fatal error: generated SPIR-V is invalid\b"
    r"|internal compiler error\b"
    r"|error\[E99997\]: Slang compilation aborted due to an exception\b"
    r"|entry point \S+ at compute is invalid:\s+expression \[\d+\] can't be introduced\b)",
    re.IGNORECASE,
)


def _reference_check(reason: str, *, output_only: bool = False) -> bool:
    """The native shader executed and failed an explicit expected-value or guard check."""
    header, _, detail = reason.partition("\n")
    match = _RUNTIME.fullmatch(header)
    if not match or "No second run repeats the kernel" in reason:
        return False
    message = match[2]
    return (
        not output_only
        and message == "its native probe changed an input or the output guard"
    ) or (
        message == "its native probe diverged from the expected output"
        and bool(detail.strip())
    )


def _slang_source(language: str, category: str, name: str) -> bool:
    # OptiX also uses nvcc, but checks a PTX program under a different contract.
    return (
        language == "slang"
        and category in ("function", "graphics")
        and not optix.is_query(name)
    )


def validator_commands(
    language: str, row_feature: dict | None = None
) -> tuple[str, ...]:
    """Commands guaranteed to have passed when the primary checker accepts a shader."""
    # The SPIR-V validator always receives the assembler's output. Other
    # chains can skip a tool, e.g. WGSL extensions validated by Naga alone.
    if language == "spirv":
        return validators.toolchain(language)
    if row_feature and _slang_source(
        language, row_feature["category"], row_feature["name"]
    ):
        target = row_feature.get("validation_target")
        if isinstance(target, str) and target in validators.SLANG_SOURCE_TARGETS:
            return validators.toolchain(language, target)
    tool = validators.TOOLS.get(language)
    return (tool,) if tool else ()


def _preview_probe(language: str, category: str) -> bool:
    return language == "hlsl" and category in ("function", "method")


def _preview_checker(language: str, feature: dict) -> str:
    if (
        _preview_probe(language, feature["category"])
        and feature.get("validation_target") == validators.HLSL_PREVIEW
    ):
        return "dxc-preview"
    return ""


def _rust_validator(profile: object) -> str:
    if isinstance(profile, str) and "spirv-val" in validators.toolchain(
        "rust", profile
    ):
        return f"spirv-val:{profile}"
    return ""


# The ordinary function probe has passed before the varying fragment draw
# needs its Rust profile. A missing validator interrupts that second check.
_RUST_DRAW = "derivative draw: profiled Rust probes require spirv-val"
_NATIVE_DRAW = f"invalid native {_RUST_DRAW}"


def _derivative_profile(source: str, target: str, feature: dict) -> str:
    if "rust" not in (source, target) or feature.get("category") != "function":
        return ""
    name = feature["name"]
    partner = vulkan_derivatives.counterpart(source, name, target)
    if not partner:
        return ""
    return vulkan_derivatives.profile("rust", name if source == "rust" else partner)


def missing_derivative_validator(entry: dict, feature: dict) -> str:
    """Recognize only the setup failure from the corresponding Rust draw."""
    target = entry.get("target") or entry.get("language")
    source = entry.get("source", target)
    if source == "rust":
        if (
            feature.get("outcome") != "supported"
            or feature.get("unrun") != [_NATIVE_DRAW]
            or feature.get("detail")
        ):
            return ""
    elif (
        target != "rust"
        or feature.get("outcome") != "wrong"
        or feature.get("detail") != _RUST_DRAW
        or feature.get("unrun")
    ):
        return ""
    if feature.get("validator", entry.get("validator")) != validators.TOOLS.get(
        target
    ) or any(
        feature.get(k)
        for k in (
            "validation_timeout",
            "reference_compiler",
            "rejected",
            "linked",
            "runtime",
            "runtime_failures",
            "withheld",
        )
    ):
        return ""
    return _derivative_profile(source, target, feature)


def validator_items(
    language: str, item: str, feature: dict, *, source: str
) -> tuple[str, ...]:
    """List compiler evidence for this program, including earlier checker identities."""
    commands = validator_commands(language, None if source else feature)
    if language == "wgsl" and feature.get("validation_target") == "tint":
        commands += ("tint",)
    profile = feature.get("rust_profile")
    reasons = feature.get("unrun")
    blocked = isinstance(reasons, list) and _NATIVE_DRAW in reasons
    if not blocked and (checker := _rust_validator(profile)):
        if language == "rust":
            commands += ("spirv-val", checker)
        elif source == "rust" and profile == _derivative_profile(
            source, language, feature
        ):
            # A Rust source also validates its own fragment before translation.
            commands += (checker,)
    # DXC was the family marker for all earlier HLSL timeouts. A named
    # preview outage additionally needs proof of the actual executable.
    if not source and (preview := _preview_checker(language, feature)):
        commands += (preview,)
    return tuple(f"validator/{command}/{item}" for command in commands)


@dataclass(frozen=True)
class _Probe:
    language: str
    direction: str
    name: str
    category: str
    reason: str
    runtime: str = ""
    source: str = ""
    check: str = ""
    group: str = ""
    shared_reference: bool = False
    companion: bool = False
    pocl_zero_sign: bool = False
    mesh_profile: bool = False
    reference_compiler: str = ""
    validation_target: str = ""
    validation_tool: str = ""

    def uniform_failure(self) -> bool:
        """This reference uses uniform arrays instead of the input row's storage buffers."""
        feature = Feature(self.source, self.category, self.name, None)
        if not pairs.uniform_shaped(feature, self.source, self.language):
            return False
        rejected = f"the uniform-shaped {self.source} probe is rejected: "
        return (
            self.reason.startswith(rejected)
            and bool(self.reason[len(rejected) :].strip())
        ) or (
            self.reason.startswith(
                f"the {self.source} probe reads and writes storage buffers, and "
            )
            and self.reason.endswith(f"; no uniform-shaped {self.source} probe yet")
        )

    def webgl_reference(self, reason: str) -> bool:
        pairs = execution.webgl_pairs
        return (
            pairs.supports(self.source, self.language)
            and pairs.measured_name(self.category, self.name)
            and reason.startswith(
                f"on {pairs.device(self.language)}, its native probe "
            )
        )

    def opencl_zero_mismatch(self) -> bool:
        """The PoCL fract reference returns both the fraction and the integral part."""
        pair = execution.gles_from_opencl
        if (
            not pair.supports(self.source, self.language)
            or self.runtime != pair.RUNTIME
            or (self.category, self.name) != ("function", "fract")
            or not _reference_check(self.reason, output_only=True)
        ):
            return False
        # fractional_parts uploads +0 and -0 first. Each input produces
        # two zeros with its sign. Require the actual PoCL word diagnostic
        # so a target failure or a different host check keeps its own key.
        match = re.fullmatch(
            r"Word ([0-3]): expected 0x([08]0{7}), got 0x([08]0{7})\. "
            r"OpenCL [0-9]+\.[0-9]+ PoCL [A-Za-z0-9_+-]+: cpu-[A-Za-z0-9_+.-]+\.",
            self.reason.partition("\n")[2],
        )
        return bool(
            match
            and match[2] == ("00000000" if int(match[1]) < 2 else "80000000")
            and match[2] != match[3]
        )

    def webgl_component_mismatch(self) -> bool:
        """Check the exact component of the original draw against the host expectation."""
        webgl = execution.webgl
        browser = self.webgl_reference(self.reason)
        stages = execution.webgl_from_gles
        native_es = (
            self.source == "gles"
            and self.language == "webgl"
            and self.runtime == stages.RUNTIME
        )
        detail = self.reason.partition("\n")[2]
        vulkan = execution.webgl_from_vulkan
        if self.runtime == vulkan.RUNTIME:
            return (
                self.language == "webgl"
                and _reference_check(self.reason, output_only=True)
                and vulkan.native_mismatch(
                    self.source, self.category, self.name, detail
                )
            )
        if native_es and self.category == "function":
            # The same component may be zero on an unmodified draw and
            # nonzero on the projection. Require the exact name and pass.
            draw = re.fullmatch(
                rf"(.{{1,120}}) {re.escape(self.name)} (original|projected|gradient|offset) draw\.",
                detail,
            )
            if not draw:
                return False
            detail = draw[1]
            expected = webgl_es_functions.expected(self.name, draw[2])
        elif not browser and not (
            native_es
            and self.name in stages.NAMES
            and execution.webgl_pairs.ORIGINALS[self.name] == self.category
        ):
            return False
        elif self.name in execution.webgl_pairs.VERTICES:
            expected = list(webgl._positions(self.name))
        elif self.name in execution.webgl_pairs.FRAGMENTS:
            # Include the other color attachment, backgrounds and depth tests.
            expected = list(webgl._pixels(self.name))
        elif self.category in webgl._SCALARS:
            expected = webgl.scalar_results(self.category).get(self.name)
        else:
            return False
        if not expected or not _reference_check(self.reason, output_only=True):
            return False
        match = re.fullmatch(
            r"Component (0|[1-9][0-9]{0,2}) is (\S{1,32}), expected (\S{1,32})\.",
            detail,
        )
        if not match:
            return False
        slot = int(match[1])
        if slot >= len(expected) or match[3] != str(expected[slot]):
            return False
        try:
            actual = float(match[2])
        except ValueError:
            return False
        # The browser serializes integral components as JSON integers.
        return (
            math.isfinite(actual)
            and (
                str(actual) == match[2] or (browser and str(actual) == match[2] + ".0")
            )
            and array("f", [actual])[0] == actual
            and actual != expected[slot]
        )

    def webgl_host_mismatch(self, reason: str) -> bool:
        """Verify the reported component of the original shader's Mesa draw."""
        pairs = execution.webgl_pairs
        if (
            self.category != "function"
            or self.name not in webgl_math.NAMES
            or not pairs.supports(self.source, self.language)
        ):
            return False
        prefix = (
            f"on {pairs.device(self.language)}, {self.name} native comparison "
            "exceeded its bound against host arithmetic at component "
        )
        if not reason.startswith(prefix):
            return False
        match = re.fullmatch(
            r"(0|[1-9][0-9]{0,2}) \((\S{1,32}) versus (\S{1,32})\)",
            reason[len(prefix) :],
        )
        if not match:
            return False
        expected = webgl_vectors.cases()[self.name][1]
        slot = int(match[1])
        if slot >= len(expected) or match[3] != str(expected[slot]):
            return False
        try:
            value = float(match[2])
        except ValueError:
            return False
        if not math.isfinite(value) or str(value) != match[2]:
            return False
        # Reuse the production bound, including its exact fourth channel,
        # for just the reported component. No optional driver is required.
        original = expected.copy()
        original[slot] = value
        return webgl_math.native_difference(self.name, original, expected) == slot

    def invalid_reference(self, reason: str | None = None) -> bool:
        """Only a direct comparison can attribute a validator error to the original source."""
        reason = self.reason if reason is None else reason
        if self.webgl_reference(reason):
            return bool(
                re.match(
                    r"on [^,]+, its native probe did not run \(invalid\)\nERROR: [0-9]+:[0-9]+: \S",
                    reason,
                )
            )
        return bool(
            self.source
            and execution.runs_pair(self.source, self.language)
            and _INVALID_REFERENCE.match(reason)
        )

    @property
    def checker(self) -> str:
        if self.shared_reference:
            return self.source
        if (
            {self.source, self.language} == {"gles", "glsl"}
            and (self.category, self.name) == ("function", gles_fences.COUNTER)
            and self.runtime == execution.opengl_pairs.device(
                self.source, self.language
            )
            and _reference_check(self.reason)
        ):
            return self.source
        if (
            self.source == hlsl_texels.LOAD.language
            and self.language == "wgsl"
            and self.category == hlsl_texels.LOAD.category
            and (
                self.name == hlsl_texels.LOAD.name
                or self.name in storage_probes.WGSL_DIMENSIONS
            )
            and self.runtime == "vulkan-lavapipe"
            and _reference_check(self.reason)
        ):
            return self.source
        # These Vulkan checks verify the native output independently of the
        # target. Each target still needs its own comparison to recover.
        if (
            self.runtime == "vulkan-lavapipe"
            and execution.runs_pair(self.source, self.language)
            and (
                storage_writes.image_store(
                    Feature(self.source, self.category, self.name, None)
                )
                or (
                    self.source == "rust"
                    and self.category == "function"
                    and self.name in rust_matrices.CHECKED
                )
            )
            and _reference_check(self.reason, output_only=True)
        ):
            return self.source
        # A mixed graphics comparison requires two different APIs. A failed
        # source draw is evidence against that source alone.
        if (
            self.runtime
            and self.runtime == execution.gles_vulkan_pairs.runtime(
                self.source, self.language, self.name, self.category
            )
            and _reference_check(self.reason, output_only=True)
        ):
            return self.source
        if self.invalid_reference() or self.webgl_host_mismatch(self.reason):
            return self.source
        # Four targets share one Slang reference and one independent host
        # calculation. Keep the per-target markers for recovery, even when
        # the same failed reference prevents all four comparisons.
        if (
            self.source == "slang"
            and self.category == "function"
            and self.name == "dst"
            and self.language in {"gles", "glsl", "hlsl", "rust"}
            and self.reference_compiler == "slangc (HLSL) then dxc"
            and self.runtime == "vulkan-lavapipe"
            and _reference_check(self.reason)
        ):
            return self.source
        return self.language

    @property
    def item(self) -> str:
        route = (
            f"{self.source}/{self.language}"
            if self.source
            else f"{self.language}/{self.direction}"
        )
        device = f"{self.check}/{self.runtime}/" if self.runtime else ""
        if self.validation_tool:
            device = f"validator/{self.validation_tool}/"
        elif self.check == "timeout":
            device = f"validator/{validators.TOOLS[self.language]}/"
        return f"{device}{route}/{self.category}/{self.name}"

    def possible_validators(self) -> tuple[str, ...]:
        # A missing secondary compiler leaves no successful validation_target.
        commands = validator_commands(self.language)
        if self.language == "wgsl":
            return validators.toolchain("wgsl")
        if self.language == "rust":
            return (*commands, "spirv-val")
        if not self.source and _preview_probe(self.language, self.category):
            return (*commands, "dxc-preview")
        if not self.source and _slang_source(self.language, self.category, self.name):
            return (*commands, *validators.SLANG_SOURCE_TARGETS.values())
        return commands

    def validation_gap(self, feature: dict) -> _Probe:
        # Source uniform checks and optional dependencies have a different contract.
        for tool in self.possible_validators():
            if self.reason == f"{tool} is not installed":
                if self.language == "rust" and tool == "spirv-val":
                    tool = _rust_validator(feature.get("rust_profile")) or tool
                return replace(self, validation_tool=tool)
        return self

    def missing_draw(self, profile: str) -> _Probe:
        return replace(
            self,
            reason=(
                _NATIVE_DRAW if not self.source or self.source == "rust" else _RUST_DRAW
            ),
            validation_tool=f"spirv-val:{profile}",
        )

    def observe_validator(
        self,
        entry: dict,
        feature: dict,
        observed: set[str],
        seen: dict[str, tuple[str, ...]],
    ) -> None:
        # An ambiguous program cannot prove either profile, even when only
        # one result mentions a secondary compiler.
        item = self.item
        if item in seen:
            observed.difference_update(seen[item])
            return
        tool = validators.TOOLS.get(self.language)
        passed = (
            feature["outcome"] == "supported"
            and feature.get("validator", entry.get("validator")) == tool
            and not feature.get("validation_timeout")
            and not feature.get("rejected")
        )
        seen[item] = (
            validator_items(self.language, item, feature, source=self.source)
            if passed
            else ()
        )
        observed.update(seen[item])

    def command(self, *, prefix: str = "", others: tuple[str, ...] = ()) -> str:
        route = (
            "--pairs published/coverage.json"
            if self.source
            else f"--direction {self.direction}"
        )
        run = " --execute" if self.runtime else ""
        if self.check == "runtime":
            run += f" --runtimes {self.runtime}"
        selectors = "".join(
            f" --feature {shlex.quote(name)}" for name in (self.name, *others)
        )
        return (
            f"python -m tools.coverage run --backend {self.language} {route}"
            f"{selectors}{run} --keep {prefix}probes --output {prefix}check.json"
        )

    def description(self) -> str:
        route = (
            f"{text.name(self.source)} to {text.name(self.language)}"
            if self.source
            else self.direction
        )
        return f"{route} {text.code(text.short(self.name))}"

    @property
    def diagnostic(self) -> tuple[str, ...]:
        """A target probe and a matrix translation can fail with the same checker diagnostic."""
        if self.companion:
            # Equal exception text does not identify the same generated shader on different routes.
            return (self.item,)
        header, _, detail = self.reason.partition("\n")
        # Native results in a direct matrix comparison come from the source.
        # A stand-in uses the target's own reference instead.
        language = self.checker
        if self.webgl_reference(self.reason):
            # The same browser rejection can be present in both direct rows.
            language = self.source
            header = header.replace(
                execution.webgl_pairs.device(self.language), execution.webgl.RUNTIME, 1
            )
        if (
            self.source
            and _reference_check(self.reason)
            and execution.runs_pair(self.source, self.language)
        ):
            language = self.source
        if (
            language == "hlsl"
            and self.category == "method"
            and (
                (
                    self.name in hlsl_texels.TARGETS
                    and _reference_check(self.reason, output_only=True)
                )
                or (
                    self.name in storage_probes.WGSL_DIMENSIONS
                    and _reference_check(self.reason)
                )
            )
        ):
            # Distinct launch payloads can expose an identical first wrong word.
            # Only an attested original shader can share a direct-row diagnosis.
            if self.source and not _buffer_reference(self):
                return language, self.category, self.name, header, detail, self.language
            return language, self.category, self.name, header, detail
        if (
            self.source
            and self.runtime == "vulkan-lavapipe"
            and self.name in execution.vulkan_draws.DEPTH_DRAWS
            and detail.startswith("depth pixel ")
            and not _fragment_reference(self)
        ):
            # A pixel location alone cannot identify the same native draw.
            return (self.item,)
        if language == "rust" and "(mesh reference " in detail:
            # The receipt and the profile must agree even across publications.
            profile = MESH_POINTS_LINES if self.mesh_profile else self.direction
            return language, self.category, self.name, header, detail, profile
        return (
            language,
            self.category,
            self.name,
            header.replace("its native probe", "the translation"),
            detail.partition("\n")[0].strip(),
        )


def _batches(items: set[str] | frozenset[str]) -> dict[str, str]:
    """An exceptional checker outage can affect thousands of probes. Keep the exact inventory per route."""
    routes = defaultdict(list)
    for item in items:
        segments = 4 if item.startswith(("runtime/", "linked/", "validator/")) else 2
        route = "/".join(item.split("/", segments)[:segments])
        routes[route].append(item)
    return {
        route: "batch/" + text.digest(*sorted(names)) for route, names in routes.items()
    }


def inventory_marker(
    items: set[str], observed: set[str] | frozenset[str]
) -> tuple[str, bool]:
    """Record individual gaps when possible, otherwise require complete evidence for each affected route."""
    marker = items_marker(items)
    if len(marker) > 24_000:
        marker = items_marker(text.digest(item) for item in items)
    batched = len(marker) > 45_000
    if batched:
        expected = _batches(observed | items)
        marker = items_marker(expected[route] for route in _batches(items))
    return marker, batched


def _finding(
    key: str,
    probes: list[_Probe],
    repository: str,
    missing_ir: set[str],
    observed: set[str],
) -> Finding:
    """A new probe or lowering can fix construction and native validation failures alone."""
    finding = _report(key, probes, repository, missing_ir, observed)
    independent = [
        p
        for p in probes
        if p.check != "uniform"
        and not _PARAMETER.fullmatch(p.reason)
        and not p.invalid_reference()
    ]
    if len(independent) == len(probes):
        return finding
    # Regenerate the inventory, reproduction, labels and weight together for stale reports.
    return replace(
        finding,
        recheck_after=("tools/coverage/",),
        independent=(
            _report(key, independent, repository, missing_ir, observed)
            if independent
            else None
        ),
    )


def _direction_commands(probes: list[_Probe]) -> list[str]:
    """Replay a shared diagnostic without requesting unaffected checks in either row."""
    if len(probes) > 20 or any(
        p.source
        or p.category != "function"
        or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", p.name)
        for p in probes
    ):
        return []
    commands = []
    for direction in ("input", "output"):
        group = [p for p in probes if p.direction == direction]
        if not 1 <= len(group) <= 10:
            return []
        first, *rest = group
        commands.append(
            first.command(prefix=direction + "-", others=tuple(p.name for p in rest))
        )
    return commands


def _webgl_math_control(names: list[str]) -> tuple[str, str]:
    """Replay just the original WebGL input route, apart from the target device."""
    limits = []
    for name in names:
        numerator, denominator = webgl_math.native_relative_tolerance(
            name
        ).as_integer_ratio()
        limits.append(f"{text.code(name)} ({numerator}/{denominator})")
    explanation = (
        f"The relative error limits for the first three channels are {', '.join(limits)}. "
        "The fourth channel must match exactly. "
        "The WebGL input command checks these functions in Chromium on SwiftShader alone."
    )
    control = _Probe(
        "webgl",
        "input",
        names[0],
        "function",
        "",
        runtime=execution.webgl.RUNTIME,
        check="runtime",
    )
    return explanation, control.command(prefix="browser-", others=tuple(names[1:]))


def _listed_names(names: list[str], *, full: bool = False) -> str:
    if full or len(names) <= 10:
        return ", ".join(names)
    return f"{', '.join(names[:10])} and {len(names) - 10} more"


def _report(
    key: str,
    probes: list[_Probe],
    repository: str,
    missing_ir: set[str],
    observed: set[str] | frozenset[str],
) -> Finding:
    probes.sort(key=lambda p: p.item)
    items = {p.item for p in probes}
    marker, batched = inventory_marker(items, observed)
    first = probes[0]
    matrix = bool(first.source)
    timeouts = any(p.check == "timeout" for p in probes)
    pipelines = [p for p in probes if p.reason == _METAL_PIPELINE]
    replay = []
    if 10 < len(pipelines) == len(probes) or all(p.companion for p in probes):
        replay = _direction_commands(probes)
    pocl = next((p for p in probes if p.pocl_zero_sign), None)
    if pocl:
        other_failure = next((p for p in probes if not p.pocl_zero_sign), None)
        title = (
            f"Check OpenCL C fract zero signs on {first.runtime}"
            if other_failure is None
            else f"Restore OpenCL C to GLSL ES comparisons on {first.runtime}"
        )
    elif first.check == "uniform":
        title = f"Check {text.name(first.source)} reference probes for {text.name(first.language)} translations"
    elif matrix and first.runtime:
        title = (
            f"Restore {text.name(first.checker)} matrix comparisons on {first.runtime}"
        )
    elif matrix and timeouts:
        title = f"Check unfinished {key.rsplit('/', 1)[-1]} matrix validations"
    elif matrix:
        tool = (
            first.validation_tool.partition(":")[0]
            or first.reason.partition(" is not installed")[0]
        )
        title = f"Provide {tool} for translation matrix checks"
    elif timeouts:
        title = f"Check unfinished {text.name(first.language)} probe validations"
    elif first.check == "linked":
        title = f"Check {text.name(first.language)} probe linking on {first.runtime}"
    elif len(pipelines) == len(probes):
        title = "Check native Metal compute pipeline failures on metal-apple"
    elif first.runtime:
        title = (
            f"Restore {text.name(first.language)} probe comparisons on {first.runtime}"
        )
    else:
        title = f"Check unmeasured native {text.name(first.language)} probes"
    groups: dict[str, list[str]] = defaultdict(list)
    for probe in probes:
        lines = probe.reason.splitlines()
        detail = (
            probe.companion
            or (matrix and first.runtime)
            or _reference_check(probe.reason)
        )
        cause = " ".join(lines[:2]) if detail else lines[0]
        if probe.runtime and probe.validation_target:
            compiler = validators.SLANG_SOURCE_TARGETS[probe.validation_target]
            cause += f" (slangc output checked as {probe.validation_target.upper()} by {compiler})"
        if probe.check == "timeout" and probe.validation_tool == "dxc-preview":
            cause = "DXC Preview for Shader Model 6.10 reported " + cause
        elif probe.check == "timeout" and probe.validation_tool == "tint":
            cause = "Tint check timed out. " + cause
        if probe.reason in (_NATIVE_DRAW, _RUST_DRAW):
            role = "native" if probe.reason == _NATIVE_DRAW else "translated"
            cause = f"Missing spirv-val for the {role} Rust derivative draw"
        groups[cause].append(probe.description())
    listed = []
    for reason, names in sorted(
        groups.items(), key=lambda entry: (-len(entry[1]), entry[0])
    ):
        shown = _listed_names(names, full=bool(replay))
        listed.append(f"{text.code(text.short(reason, 260))} — {shown}")
    intro = [
        f"The coverage workflow could not verify {text.count(len(probes), 'probe')}. "
        "A missing check leaves the result unknown. A compiler or driver limitation can also cause this."
    ]
    if any(probe.companion for probe in probes):
        intro.append(
            "The original probe passed validation. A required companion shader could not be prepared, "
            "so its comparison has no result. Check the companion translation and glslangValidator log "
            "before investigating the driver."
        )
    construction = sum(bool(_PARAMETER.fullmatch(probe.reason)) for probe in probes)
    if timeouts:
        intro.append(
            "A compiler exceeded its time limit. Retry with the same tool and options. "
            "A timeout on a translation still counts against coverage, but the compiler has not rejected the shader."
        )
    if pipelines:
        intro.append(
            "Metal compiled the native reference source but failed to create its compute pipeline. "
            "Another check ran on the same Apple runtime. Reproduce on the worker and check GPU feature "
            "support before comparing the translation."
        )
    if first.check == "uniform":
        intro.append(
            "This target has no storage buffers. The matrix needs a separate source probe that reads "
            "uniform arrays. Check `tools/coverage/uniform_probes.py` and validate the fragment shader "
            "with the source compiler before translating it."
        )
    if construction:
        intro.append(
            "The probe builder lacks an argument for one or more parameter types. "
            "Check the selected overload and the type handling in `tools/coverage/dialect.py`. "
            "Validate the generated input or CrossGL probe before judging the translation."
        )
    invalid = [probe for probe in probes if probe.invalid_reference()]
    host_checks = sorted({p.name for p in probes if p.webgl_host_mismatch(p.reason)})
    browser_checks = sorted(
        {p.name for p in probes if p.source == "webgl" and p.shared_reference}
    )
    extra = []
    if browser_checks:
        names = set(browser_checks)
        draws = execution.webgl_pairs
        components = []
        if names.intersection(draws.VERTICES):
            components.append("vertex feedback")
        if names.intersection(draws.FRAGMENTS):
            components.append("fragment pixels")
        if components:
            if names.difference(draws.ORIGINALS):
                components.append("scalar results")
            what = " and ".join(components)
            problem = f"WebGL {what} in Chromium differed from the expected components."
        else:
            problem = (
                "A WebGL scalar probe in Chromium differed from its expected component."
            )
        intro.append(
            f"{problem} Check the original shader and the host calculation. The translation remains unmeasured."
        )
    if host_checks:
        intro.append(
            ("For the math checks, the" if browser_checks else "The")
            + " unchanged WebGL shader passed its Chromium check. On the target's Mesa context "
            "it differed from host arithmetic by more than the native reference bound. "
            "The comparison with the translation remains unmeasured."
        )
    if invalid:
        if invalid[0].webgl_reference(invalid[0].reason):
            intro.append(
                "Chromium rejected a WebGL reference shader before the device comparison."
            )
        else:
            intro.append(
                "The SPIR-V validator rejected a native reference before the runtime could compare "
                "the translation. Check the original probe and its compiler output on the same Vulkan host."
            )
        if len(invalid) < len(probes):
            # Keep separate artifacts when the same checker also rejected a translation.
            first = next(p for p in probes if not p.invalid_reference())
            extra = [invalid[0].command(prefix="reference-")]
            intro.append("The second command isolates the rejected native reference.")
    elif pocl:
        intro.append(
            "The original OpenCL C `fract` kernel on PoCL returned a zero with a different sign "
            "from the host expectation. Check both the fraction and the integral output. "
            "The comparison with the GLSL ES translation remains unmeasured."
        )
        if other_failure is not None:
            first = other_failure
            extra = [pocl.command(prefix="reference-")]
            intro.append("The second command isolates the OpenCL C reference check.")
    elif (
        first.source == "gles" and first.language == "webgl" and first.shared_reference
    ):
        names = {p.name for p in probes if p.shared_reference}
        stages = execution.webgl_from_gles
        if names & stages.VERTICES:
            outputs = "vertex feedback"
            if names & (stages.FRAGMENTS | webgl_es_functions.NAMES):
                outputs += " and fragment pixels"
            problem = (
                f"GLSL ES {outputs} on llvmpipe differed from the expected values."
            )
        else:
            problem = "A GLSL ES fragment on llvmpipe differed from its expected pixel."
        intro.append(
            f"{problem} Check the original shader and the host calculation. "
            "The WebGL translation remains unmeasured."
        )
    elif (
        first.shared_reference and first.runtime == execution.webgl_from_vulkan.RUNTIME
    ):
        intro.append(
            "The original Vulkan fragment on lavapipe differed from the expected RGBA32F "
            "pixel. Check the fragment, attachment and host expectation. "
            "The WebGL translation remains unmeasured."
        )
    elif not browser_checks and any(_reference_check(probe.reason) for probe in probes):
        intro.append(
            "A native reference shader ran and failed a value or buffer check. Verify the input data, "
            "expected output and buffer bindings before comparing the translation."
        )
    elif matrix and any(
        p.reason.startswith("on webgpu-vulkan, invalid native readback") for p in probes
    ):
        intro.append(
            "WebGPU runs a WGSL reference in place of the source shader. Check that it writes each "
            "expected output and leaves the final guard word intact before comparing the translation."
        )
    elif (
        matrix
        and first.runtime
        and not (host_checks or browser_checks or first.companion)
    ):
        intro.append(
            "The reference compiled, but the checker could not compare the translated shader. "
            "Validate the emitted program with the same compiler and target environment."
        )
    if batched:
        intro.append(
            "This outage covers too many probes to list individually. Recovery requires a complete rerun "
            "of the same probe inventory for each affected route."
        )
    if host_checks:
        explanation, control = _webgl_math_control(host_checks)
        intro.append(explanation)
        extra.append(control)
    others = tuple(
        name for name in (*host_checks, *browser_checks) if name != first.name
    )
    languages = {p.language for p in probes} | {p.source for p in probes if p.source}
    if any(
        p.direction == "output" and f"{p.language}/{p.name}" in missing_ir
        for p in probes
    ):
        languages.add(ir.LANGUAGE)
        intro.append(
            "The CrossGL IR row also lacks evidence for operations behind these probes."
        )
    setup = []
    if matrix:
        setup = [
            "Use the published coverage branch, including its split feature files, to select the matrix cells.",
            "",
        ]
    done = (
        "the named checker returns a verdict for every listed probe"
        if first.runtime
        else "the checker returns a verdict for every listed probe"
    )
    return Finding(
        key,
        text.short(title),
        text.body(
            [MARKER.format(key), marker],
            [
                intro,
                [
                    "### Reproduce",
                    "",
                    *setup,
                    "```bash",
                    *(
                        [
                            "git fetch origin coverage",
                            "git worktree add --detach published FETCH_HEAD",
                        ]
                        if matrix
                        else []
                    ),
                    *(replay or [first.command(others=others), *extra]),
                    "```",
                    "",
                    text.fence(first.reason),
                    *([text.fence(pocl.reason)] if pocl and extra else []),
                ],
                ["### Affected checks", "", *text.bullets(listed, 6)],
                [
                    "### What to check",
                    "",
                    (
                        "Reproduce both directions"
                        if replay
                        else "Reproduce the first case"
                    )
                    + " with the pinned tools from the coverage workflow. Check the native "
                    "probe, compiler options and runner capabilities before changing the translator. Preserve the "
                    "reference check and add a regression test. If the device cannot implement this operation, "
                    "document the limitation and which device can exercise it.",
                ],
            ],
            repository,
            done,
        ),
        (
            LABEL,
            "enhancement",
            "area:ci",
            *sorted({text.backend_label(l) for l in languages}),
            (
                "priority:medium"
                if matrix or any("harness-error" in cause for cause in groups)
                else "priority:low"
            ),
            "effort:medium",
        ),
        weight=len(probes),
    )


def _devices(value: str) -> set[str]:
    return {device.strip() for device in value.split(",")} - {""}


def _stable(reason: str) -> str:
    """Keep the shader, role and location independent of the runner and batch order."""
    if not reason:
        return ""
    if "crosstl-coverage-" not in reason:
        return reason
    return _SCRATCH.sub(r"\1", _EXECUTION_CASE.sub(r"\1\2", reason))


def _executing(row: dict) -> bool:
    return (
        row.get("executes") is True
        and type(row.get("executed")) is int
        and row["executed"] >= 0
    )


def _gles_counter_mismatch(name: str, detail: str) -> bool:
    """Require a complete readback for one of the three host-supplied counter values."""
    match = re.fullmatch(
        r"From ([0-9]{1,10}) the returned word and counter are "
        r"\(([0-9]{1,10}), ([0-9]{1,10})\), expected \(([0-9]{1,10}), ([0-9]{1,10})\)\.",
        detail,
    )
    if not match:
        return False
    old, returned, final, expected_return, expected_final = map(int, match.groups())
    return (
        old in gles_counters.INITIAL_VALUES
        and max(returned, final) <= 0xFFFFFFFF
        and (expected_return, expected_final) == gles_counters.expected(name, old)
        and (returned, final) != (expected_return, expected_final)
    )


def _rgba_mismatch(detail: str) -> bool:
    """The image functions bind a single RGBA32F image. Require both complete texels."""
    match = re.fullmatch(
        r"Image texel \(\d+, \d+\) in image 0 is \[([^\]]+)\], expected \[([^\]]+)\]\.",
        detail,
    )
    if not match:
        return False
    try:
        found, expected = (
            tuple(map(float, vector.split())) for vector in match.groups()
        )
    except ValueError:
        return False
    return (
        len(found) == len(expected) == 4
        and all(map(math.isfinite, expected))
        and found != expected
    )


def _gles_reference_failure(probe: _Probe, message: str, detail: str) -> bool:
    """A linked ES reference failed one of the host's resource-specific checks."""
    name = probe.name
    layout = "its native probe has an invalid layout: "
    for probes, mismatch in (
        (gles_fragments.PROBES, gles_fragments.NATIVE_MISMATCH),
        *gles_feedback.STAGES.values(),
    ):
        if name in probes and probe.category == probes[name]:
            if detail:
                return False
            return message == mismatch or message == gles_qualifiers.NATIVE_MISSING.get(
                name
            )
    if name in gles_atomics.OPERATIONS:
        return probe.category == "function" and message in {
            "native atomic update differs from the expected words",
            "native atomic return differs from the expected words",
        }
    if name in gles_atomics.SHARED:
        return (
            probe.category == "compute"
            and message
            == "native shared atomic results differ from the expected values"
        )
    if name in gles_fences.PROBES:
        if probe.category != "function" or probe.group != glsl_fences.GROUP:
            return False
        check = gles_fences.NATIVE_CHECK
        return (
            message == check + execution._BROKEN["memory-corruption"] and not detail
        ) or (
            message == check + execution.DIVERGED
            and detail in {gles_fences.MISMATCH, gles_fences.RAW_MISMATCH}
        )
    if name in gles_shared.PROBES or name == "barrier":
        if name == "barrier":
            if probe.category != "function" or probe.group != gles_shared.BARRIER.group:
                return False
            if message == gles_shared.NO_BARRIER and not detail:
                return True
            mismatch = gles_shared.WORD_MISMATCH
        elif probe.category == "compute":
            mismatch = gles_shared.MISMATCH
        else:
            return False
        check = "native shared probe failed the host check: "
        return (
            message == check + execution._BROKEN["memory-corruption"] and not detail
        ) or (message == check + execution.DIVERGED and detail == mismatch)
    if name in gles_counters.PROBES:
        check = "native counter probe failed the host check: "
        return probe.category == "function" and (
            message == layout + "expected one atomic counter at binding and offset zero"
            or message == check + execution._BROKEN["memory-corruption"]
            or (
                message == check + execution.DIVERGED
                and _gles_counter_mismatch(name, detail)
            )
        )
    if name.startswith("uniform-"):
        return probe.category == "resource" and (
            message == "native probe did not respond to the uniform inputs"
            or message == layout + "expected one uniform block at binding 3"
            or bool(
                re.fullmatch(
                    layout + r"unexpected uniform block size of \d+ bytes", message
                )
            )
        )
    if name in gles_samplers.PROBES:
        category = "function" if name in gles_samplers.FUNCTIONS else "resource"
        return probe.category == category and message in {
            "native probe did not reflect the supplied texture data or dimensions",
            layout + "unexpected sampler type, array length or texture unit",
        }
    if name not in gles_images.PROBES:
        return False
    atomic = name in gles_images.OPERATIONS
    function = name in gles_images.FUNCTIONS
    if probe.category != ("function" if atomic or function else "resource"):
        return False
    if message.startswith(layout):
        if function:
            return message == layout + "expected 1 rgba32f image(s) at unit 8"
        expected = "1 r32ui" if atomic else r"[12] (?:rgba32f|rgba8|r32f|r32ui)"
        slot = 8 if atomic else 4
        return bool(
            re.fullmatch(
                rf"{layout}expected {expected} image\(s\) at unit {slot}", message
            )
        )
    check = "native image probe failed the host check: "
    if message == check + execution._BROKEN["memory-corruption"]:
        return True
    if message != check + execution.DIVERGED:
        return False
    if function:
        return detail == gles_image_functions.MISMATCH[name] or _rgba_mismatch(detail)
    words = (
        "The returned words differ from the previous image contents."
        if atomic
        else "Expected a zero output word."
    )
    return detail == words or bool(
        re.fullmatch(
            r"Image texel \(\d+, \d+\) in image \d+ is \[[^]]+\], expected \[[^]]+\]\.",
            detail,
        )
    )


def _readback_failure(
    probe: _Probe, device: str, message: str, detail: str, observed: set[str]
) -> bool:
    """A direct host tried the reference but could not verify its output."""
    host = probe.language, device
    if host == ("wgsl", "webgpu-vulkan"):
        lane = re.fullmatch(
            r"invalid native readback(?: at lane ([0-9]{1,3}))?", message
        )
        if not lane or (lane[1] is not None and int(lane[1]) > execution.THREADS):
            return False
        # Only the row's election check can fail without a specific lane.
        # The last word of a workgroup readback is the trailing guard.
        return not probe.source or (
            lane[1] is not None
            and probe.category == "compute"
            and execution.stands_in(probe.source, probe.language)
        )
    if probe.source:
        return False
    if host in execution.memory_fences.PROFILES:
        fences = execution.memory_fences
        return (
            not detail
            and probe.category == "function"
            and fences.checked(probe.language, probe.group, probe.name)
            and message in (
                fences.unverified(role, probe.name, fences.PROFILES[host])
                for role in ("its native probe", "the translation")
            )
        )
    if host == ("gles", "opengles-llvmpipe"):
        if replace(probe, runtime=device, check="linked").item not in observed:
            return False
        if _gles_reference_failure(probe, message, detail) or message in {
            "its native probe did not produce a valid readback",
            "the harness recorded no readback",
        }:
            return True
        partial = "its native probe leaves output lanes unwritten"
    elif host == ("opencl", "opencl-pocl"):
        from tools.coverage import opencl_compute, opencl_groups, opencl_results

        if message == opencl_results.MISMATCH:
            return probe.category == "function" and opencl_results.checked(
                probe.name, probe.group
            )
        if opencl_groups.checked(
            probe.name, probe.group
        ) and message == opencl_groups.mismatch(probe.group):
            return probe.category == "function"
        scalar = opencl_compute.scalar_check(probe.name, probe.group)
        if scalar and message == scalar.MISMATCH:
            return probe.category == "function"
        exact = opencl_compute.exact_words(probe.name, probe.group)
        if exact and message == opencl_compute.native_mismatch(exact, probe.name):
            if exact is gles_opencl_calls:
                return probe.category == exact.category(probe.name)
            if exact is gles_opencl_shared:
                return probe.category == "compute"
            if exact is gles_opencl_buffers:
                return probe.category == "resource"
            return probe.category == "function"
        if message == "native atomic update did not produce the expected changes":
            from tools.coverage import opencl_atomics

            # Only deterministic operations get a separately computed expected
            # output. A failed layout check never reaches the native launch.
            return (
                probe.category == "function"
                and isinstance(probe.group, str)
                and probe.name in opencl_atomics.OPERATIONS.get(probe.group, {})
            )
        if message in {
            "native probe changed an input or a guard",
            "native probe interrupted",
        }:
            return True
        partial = "native probe did not produce a complete bounded output"
    else:
        return False
    # Older hosts marked the conditional probe as incomplete because it deliberately
    # leaves two lanes untouched. Only an explicit mismatch of its write pattern counts.
    if probe.name == "short-circuit-logic":
        return message == "native conditional writes differ from the expected pattern"
    return message == partial


def _companion_device(probe: _Probe, reason: str) -> str:
    """A failed companion never reaches the runner that normally supplies the device label."""
    header = reason.partition("\n")[0]
    if not probe.source and probe.direction not in {"input", "output"}:
        return ""
    source, target = probe.source, probe.language
    browser = execution.webgl_pairs
    if (
        header in {
            "projected fragment did not translate",
            "translated projection failed validation",
        }
        and browser.supports(source, target)
        and probe.name not in browser.ORIGINALS
        and browser.measured_name(probe.category, probe.name)
    ):
        return browser.device(target)
    if probe.category != "function":
        return ""
    devices = execution.opengl_pairs.DEVICES
    if (
        {source, target} == {"gles", "glsl"}
        and probe.name == gles_fences.COUNTER
        and header in {
            "the fence exchange did not translate",
            "the translated fence exchange failed validation",
        }
    ):
        return execution.opengl_pairs.device(source, target)
    if (
        header == "the fence exchange did not translate"
        and not source
        and target == "gles"
        and probe.group == glsl_fences.GROUP
        and probe.name in gles_fences.PROBES
    ):
        return devices[target]
    if (
        header in {
            "the gradient probe did not translate",
            "the translated gradient failed validation",
        }
        and probe.name in gles_fragment_textures.SIGNATURES
    ):
        if not source and target == "glsl" and probe.group == "texture-functions":
            return devices[target]
        if {source, target} == {"glsl", "gles"}:
            return f"{devices[source]}-to-{devices[target]}"
    return ""


def _failed_companion(probe: _Probe) -> bool:
    """Only unexpected exceptions and explicit compiler failures merit a report."""
    header, _, detail = probe.reason.partition("\n")
    if header.endswith(" failed validation"):
        return bool(detail.strip())
    # Typed diagnostic refusals use the same header as unexpected exceptions.
    if probe.direction == "output":
        detail = detail.removeprefix("CrossGL probe check failed: ")
    return bool(text.exception_name(detail))


def _missing_checks(
    entry: dict,
    feature: dict,
    probe: _Probe,
    *,
    observed: set[str] | None = None,
    metal_running: bool = False,
) -> Iterator[_Probe]:
    """A missing verdict on one runtime can coexist with a measured result on another."""
    reasons = feature.get("unrun", [])
    if (
        not isinstance(reasons, list)
        or not all(isinstance(reason, str) for reason in reasons)
        or not isinstance(feature.get("runtime_failures", {}), dict)
        or any(
            not isinstance(feature.get(field, ""), str)
            for field in ("runtime", "linked")
        )
    ):
        return
    devices = {
        field: _devices(feature.get(field, "")) for field in ("runtime", "linked")
    }
    blocked = {("runtime", device) for device in feature.get("runtime_failures", {})}
    missing = {}
    for reason in sorted({_stable(reason) for reason in reasons}):
        match = _RUNTIME.match(reason)
        if not match:
            if observed is None or not (device := _companion_device(probe, reason)):
                continue
            failure = replace(
                probe, reason=reason, runtime=device, check="runtime", companion=True
            )
            # A contradictory runtime cannot prove recovery. The original may still link.
            observed.discard(failure.item)
            if (
                feature["outcome"] == "supported"
                and feature.get("validator", entry.get("validator"))
                == "glslangValidator"
                and not feature.get("validation_timeout")
                and not feature.get("rejected")
                and not feature.get("withheld")
                and not devices["runtime"]
                and not blocked
                and len(set(reasons)) == 1
                and _failed_companion(failure)
            ):
                yield failure
            continue
        device, message = match.groups()
        detail = reason.partition("\n")[2].strip()
        if observed is not None and (
            _reference_check(reason)
            or (
                message == hlsl_texels.PARTIAL
                and device == "vulkan-lavapipe"
                and detail
                and probe.category == "method"
                and probe.name in hlsl_texels.TARGETS
                and (
                    (not probe.source and probe.language == "hlsl")
                    or (
                        probe.source == "hlsl"
                        and probe.language in hlsl_texels.TARGETS[probe.name]
                    )
                )
            )
            or _readback_failure(probe, device, message, detail, observed)
            or (metal_running and reasons == [_METAL_PIPELINE])
        ):
            field = "runtime"
            actionable = True
        elif probe.source:
            # _judge requires a reference verdict. Earlier compilation failures have a
            # separate diagnostic only if the reference produced SPIR-V.
            field = "runtime"
            compiler = validators.TOOLS.get(probe.language)
            actionable = (
                probe.invalid_reference(reason)
                or (
                    probe.webgl_host_mismatch(reason)
                    and not feature.get("validation_timeout")
                    and all(
                        r == reason or not r.startswith(f"on {device},")
                        for r in reasons
                    )
                )
                or (
                    _TRANSLATED.fullmatch(message)
                    and detail
                    and "No second run repeats the kernel" not in reason
                )
                or (
                    compiler
                    and message == f"{compiler} writes no SPIR-V for the translation"
                    and _INVALID_EMISSION.match(detail)
                )
            )
        elif linking.missing_verdict(message):
            field = "linked"
            actionable = not re.search(
                r"extension .+ unsupported in \w+ shader", reason
            )
        else:
            field = "runtime"
            actionable = (
                _EXECUTION.fullmatch(message)
                and "No second run repeats the kernel" not in reason
            )
        # Conflicting fields do not establish either a missing check or a recovery.
        if (
            device not in devices[field]
            and (field, device) not in blocked
            and actionable
        ):
            missing.setdefault((field, device), reason)
    for (field, device), reason in missing.items():
        # Only an unambiguous native diagnostic can identify the original shader.
        failure = replace(probe, reason=reason, runtime=device, check=field)
        if (
            device in (
                execution.webgl_from_gles.RUNTIME,
                execution.webgl_from_vulkan.RUNTIME,
            )
            or (
                probe.language == "webgl"
                and (
                    probe.source == "gles"
                    or (
                        probe.source in execution.webgl_from_vulkan.LANGUAGES
                        and probe.name in execution.webgl_from_vulkan.NAMES
                    )
                )
            )
        ) and _reference_check(reason):
            if (
                feature.get("validator", entry.get("validator")) == "glslangValidator"
                and not feature.get("validation_timeout")
                and not feature.get("withheld")
                and not feature.get("rejected")
                and not devices["runtime"]
                and not blocked
                and len(set(reasons)) == 1
                and failure.webgl_component_mismatch()
            ):
                yield replace(failure, shared_reference=True)
            continue
        if (probe.mesh_profile or probe.source in {"webgl", "opencl"}) and any(
            _stable(other) != reason and other.startswith(f"on {device},")
            for other in reasons
        ):
            failure = replace(failure, mesh_profile=False)
        elif (
            probe.source == "webgl"
            and not feature.get("validation_timeout")
            and failure.webgl_component_mismatch()
        ):
            failure = replace(failure, shared_reference=True)
        elif not feature.get("validation_timeout") and failure.opencl_zero_mismatch():
            # Keep the existing target/device issue. Otherwise the original marker
            # can appear twice while another probe on the target is still blocked.
            failure = replace(failure, pocl_zero_sign=True)
        yield failure


def _abbreviated_checks(
    language: str, checks: list[str], items: frozenset[str]
) -> dict[str, str]:
    """Match one abbreviated list only when the complete inventory reproduces it."""
    abbreviated = [line for line in checks if line.endswith(" more")]
    if len(abbreviated) != 1:
        return {}
    (short,) = abbreviated
    names = {}
    for item in sorted(items):
        route = item.split("/", 2)[-1] if item.startswith("validator/") else item
        parts = route.split("/", 3)
        if (
            len(parts) != 4
            or parts[0] != language
            or parts[1] not in ("input", "output")
        ):
            return {}
        language, direction, category, name = parts
        label = _Probe(language, direction, name, category, "").description()
        if label in names:
            return {}
        names[label] = item
    for line in checks:
        if line != short:
            for label in line.partition(" — ")[2].split(", "):
                if names.pop(label, None) is None:
                    return {}
    reason, _, shown = short.partition(" — ")
    if shown != _listed_names(list(names)):
        return {}
    return dict.fromkeys(names.values(), reason)


def previous_validator_items(
    key: str, body: str, items: frozenset[str]
) -> frozenset[str]:
    """An earlier missing-checker report recorded just the program, without the tool."""
    # Secondary checks used plain markers even alongside a tool-specific
    # outage. Only upgrade those when the listed secondary tool agrees.
    mixed = any(item.startswith("validator/") for item in items)
    secondary = {
        "probe/slang/validator": tuple(validators.SLANG_SOURCE_TARGETS.values()),
        "probe/rust/validator": ("spirv-val",),
        "probe/hlsl/validator": ("dxc-preview",),
        "probe/wgsl/validator": ("tint",),
        "pair-check/tint": ("tint",),
        "pair-check/spirv-val": ("spirv-val",),
    }
    if mixed and key not in secondary:
        return items
    body = body.replace("\r\n", "\n")
    checks = (
        body.partition("### Affected checks\n\n")[2].partition("\n\n")[0].splitlines()
    )

    remainder = (
        _abbreviated_checks(key.split("/")[1], checks, items)
        if key in secondary and key.startswith("probe/")
        else {}
    )

    def previous(item: str) -> str:
        route = item.split("/", 3)
        if len(route) != 4:
            return item
        first, second, category, name = route
        row = key == make_key("probe", first, "validator")
        target = first if row else second
        probe = _Probe(
            target,
            second if row else "pair",
            name,
            category,
            "",
            source="" if row else first,
        )
        # In a mixed report require an explicit entry or a unique reconstructed list.
        for tool in probe.possible_validators():
            if mixed and tool not in secondary[key]:
                continue
            if key == "pair-check/spirv-val" and mixed and target != "rust":
                continue
            if not row and key != make_key("pair-check", tool):
                continue
            reason = f"- `{tool} is not installed`"
            if remainder.get(item) == reason or any(
                line.startswith(reason + " — ")
                and (
                    (len(checks) == 1 and (not mixed or key == "pair-check/spirv-val"))
                    or probe.description() in line
                )
                for line in checks
            ):
                return replace(probe, validation_tool=tool).item
        return item

    return frozenset(map(previous, items))


def observations(items: set[str] | frozenset[str]) -> frozenset[str]:
    """Match the earlier issue's marker even after a large outage shrinks to just one failing probe."""
    return frozenset(
        items | {text.digest(item) for item in items} | set(_batches(items).values())
    )


def _rejected_probes(issue: Issue, language: str) -> frozenset[str]:
    """Only a closed list of native rejections can coexist with a new tool outage."""
    if (
        issue.state != "closed"
        or issue.reason != "not_planned"
        or LIMITATION not in issue.labels
        or LABEL not in issue.labels
        or issue.title != f"Check unmeasured native {text.name(language)} probes"
        or key_of(issue.body) != issue.key
    ):
        return frozenset()
    body = issue.body.replace("\r\n", "\n")
    checks = (
        body.partition("### Affected checks\n\n")[2].partition("\n\n")[0].splitlines()
    )
    # The report shows at most six reasons but stores every program in its marker.
    if len(checks) == 7 and re.fullmatch(r"- and [1-9]\d* more", checks[-1]):
        checks.pop()
    if not checks or not all(
        line.startswith("- `the probe itself is rejected:") for line in checks
    ):
        return frozenset()
    items = items_of(body)
    inventory = f"{items_marker(items)}\nThe coverage workflow could not verify {text.count(len(items), 'probe')}."
    if inventory not in body or not all(
        re.fullmatch(rf"{re.escape(language)}/(?:input|output)/[^/]+/.+", item)
        for item in items
    ):
        return frozenset()
    return items


@dataclass(frozen=True)
class _NativeChecks(Scan):
    repository: str = field(kw_only=True)
    outages: dict[str, list[_Probe]] = field(kw_only=True)

    def findings_for(self, managed: dict[str, Issue]) -> list[Finding]:
        """Do not fold a new compiler outage into a settled language limitation."""
        results = []
        for finding in self.findings:
            previous = managed.get(finding.key)
            probes = self.outages.get(finding.key)
            if previous and probes:
                try:
                    outage = self._outage(previous, probes, managed)
                except ValueError:
                    # An unreadable inventory cannot prove that a failure is new.
                    outage = None
                if outage:
                    # Preserve any historical measurement notice from for_checkout.
                    note = finding.body.partition(MARKER.format(finding.key))[0]
                    finding = replace(outage, body=note + outage.body)
            results.append(finding)
        return results

    def _outage(
        self, previous: Issue, probes: list[_Probe], managed: dict[str, Issue]
    ) -> Finding | None:
        language = probes[0].language
        rejected = _rejected_probes(previous, language)
        if not rejected:
            return None
        key = make_key("probe", language, "toolchain")
        covered = set()
        for other in managed.values():
            if other.key == key or not other.key.startswith(("probe/", "pair-check/")):
                continue
            if (
                other.state == "open"
                or other.reason == "not_planned"
                or LIMITATION in other.labels
            ):
                covered.update(items_of(other.body))
        distinct = [
            p
            for p in probes
            if p.item.split("/", 2)[2] not in rejected
            and p.item not in covered
            and text.digest(p.item) not in covered
        ]
        if not distinct:
            return None
        report = _report(
            key, distinct, self.repository, set(), self.observed or frozenset()
        )
        return replace(report, title=f"Restore {text.name(language)} probe validation")


def rows(
    report: dict, repository: str, *, diagnosed: set[tuple[str, ...]] | None = None
) -> Scan:
    """One issue per language for native probe validation and one per language and runtime for missing verdicts."""
    outages: dict[str, list[_Probe]] = defaultdict(list)
    groups: dict[str, list[_Probe]] = defaultdict(list)
    observed = set()
    seen = {}
    missing_ir = set()
    for row in report["backends"]:
        language, direction = row["language"], row["direction"]
        if language == ir.LANGUAGE:
            missing_ir.update(
                m
                for f in row.get("features", ())
                if f["outcome"] == "untested"
                for m in f.get("members", ())
            )
            continue
        if not row.get("offered"):
            continue
        executing = _executing(row)
        metal_running = (
            language == "metal"
            and direction in {"input", "output"}
            and row.get("validator") == "metal"
            and any(device == "metal-apple" for _, device in successful_executions(row))
        )
        other_device = independently_unrun(row)
        # Even a mismatch proves the checker ran. Require the same counters as the translation bug trackers.
        for field, verdicts in (
            ("runtime", execution_verdicts),
            ("linked", link_verdicts),
        ):
            for feature, device in verdicts(row):
                probe = _Probe(
                    language,
                    direction,
                    feature["name"],
                    feature["category"],
                    "",
                    runtime=device,
                    check=field,
                )
                observed.add(probe.item)
        for feature in row.get("features", ()):
            name = feature["name"]
            detail = _stable(feature.get("detail") or "")
            target = feature.get("validation_target")
            probe = _Probe(
                language,
                direction,
                name,
                feature["category"],
                detail,
                group=feature.get("group", ""),
                mesh_profile=feature.get("rust_profile") == MESH_POINTS_LINES,
                validation_target=(
                    target
                    if language == "slang"
                    and feature.get("validator", row.get("validator")) == "slangc"
                    and feature["outcome"] == "supported"
                    and isinstance(target, str)
                    and target in validators.SLANG_SOURCE_TARGETS
                    else ""
                ),
            )
            probe.observe_validator(row, feature, observed, seen)
            if profile := missing_derivative_validator(row, feature):
                gap = probe.missing_draw(profile)
            elif tool := timed_out(row, feature):
                gap = replace(
                    probe,
                    check="timeout",
                    reason=(
                        _stable(feature["unrun"][0])
                        if feature["outcome"] == "supported"
                        else detail
                    ),
                    validation_tool=_preview_checker(language, feature) or tool,
                )
            elif feature["outcome"] == "untested" and (
                detail.startswith(
                    ("the probe itself is rejected:", "needs the OptiX SDK headers")
                )
                or _MISSING.match(detail)
                or _PARAMETER.fullmatch(detail)
                or (
                    language in ("glsl", "gles")
                    and feature["category"] == "function"
                    and feature.get("group") == glsl_fences.GROUP
                    and name in glsl_fences.NAMES
                    and detail.startswith(glsl_fences.UNKNOWN + " ")
                )
            ):
                gap = probe.validation_gap(feature)
            else:
                gap = None
            if gap:
                key = make_key("probe", language, "validator")
                groups[key].append(gap)
                if (
                    (gap.check == "timeout" or gap.validation_tool)
                    and feature.get("validator", row.get("validator"))
                    == validators.TOOLS.get(language)
                    and not feature.get("rejected")
                    and not feature.get("runtime")
                ):
                    outages[key].append(gap)
                continue
            if feature["outcome"] in _MEASURED:
                observed.add(probe.item)
                if (
                    feature["outcome"] == "supported"
                    or (feature["category"], name) in other_device
                ) and feature.get("unrun"):
                    for missing in _missing_checks(
                        row,
                        feature,
                        probe,
                        observed=observed if executing else None,
                        metal_running=metal_running,
                    ):
                        key = make_key(
                            "probe", language, missing.check, missing.runtime
                        )
                        groups[key].append(missing)
                        if diagnosed is not None and missing.check == "runtime":
                            diagnosed.add(missing.diagnostic)
    return _NativeChecks(
        "native probe checks",
        [
            _finding(key, probes, repository, missing_ir, observed)
            for key, probes in sorted(groups.items())
        ],
        ("probe/",),
        "Every affected native probe now has a verdict from its checker.",
        repository=repository,
        outages=outages,
        commit=report.get("commit") or "",
        observed=observations(observed),
    )


_OPERATOR_REFERENCES = {
    "array-of-arrays": "nested-array elements",
    "vector-dynamic-index": "dynamically indexed components",
    "matrix-vector-product": "matrix-vector products",
    "array-copy": "array copies",
    "diagonal-matrix": "diagonal matrix sums",
    "vector-compound-assignment": "vector compound assignments",
    "matrix-array": "matrix array elements",
    "matrix-from-vectors": "matrix columns",
    "matrix-indexing": "indexed matrix columns",
    "non-square-matrix": "rectangular matrix products",
    "bool-vector-conversion": "boolean vector conversions",
    "bool-vector-logic": "boolean vector logic",
    "vector-comparison": "floating vector comparisons",
    "vector-conversion": "numeric vector conversions",
    "vector-truncation": "truncated vector components",
    "swizzle": "swizzled vector components",
    "matrix-resize": "resized matrix components",
    "matrix-negation": "negated matrix components",
    "vector-scalar-arithmetic": "vector-scalar arithmetic",
    "vector-array": "vector array components",
    "vector-unary-operators": "vector unary components",
    "vector-scalar-product": "vector-scalar products",
    "matrix-compound-assignment": "compound matrix assignments",
    "matrix-product": "matrix products",
    "vector-matrix-product": "vector-matrix products",
    "vector-conditional": "selected vector components",
    "integer-vector-comparison": "integer vector comparisons",
    "vector-shift": "shifted vector components",
    "vector-bitwise": "bitwise vector components",
    "unsigned-vector-arithmetic": "unsigned vector arithmetic",
    "integer-literal-limits": "integer literal boundaries",
    "chained-assignment": "chained assignments",
    "float-comparison": "comparison mask",
    "bitwise-logic": "bitwise intermediates",
    "unsigned-negation": "unsigned negations",
    "unsigned-float-conversion": "float and unsigned conversions",
    "integer-to-float": "signed and unsigned integer conversions",
    "signed-comparison": "comparison mask",
    "signed-to-unsigned": "signed and unsigned integer casts",
    "unsigned-comparison": "comparison mask",
    "unsigned-division": "unsigned quotient and remainder",
    "unsigned-shift": "unsigned shifts",
    "unsigned-wraparound": "wrapped sum, product and difference",
}


def _operator_reference(probe: _Probe) -> bool:
    """The first bad native word and a receipt for the shader and its full oracle."""
    rule = _OPERATOR_REFERENCES.get(probe.name)
    if (
        probe.runtime != "vulkan-lavapipe"
        or probe.category != rounded_sums.CATEGORIES.get(
            probe.name, scalar_operators.category(probe.name)
        )
        or not rule
        or not execution.runs_pair(probe.source, probe.language)
        or not _reference_check(probe.reason, output_only=True)
    ):
        return False
    match = re.fullmatch(
        rf"the native {re.escape(probe.name)} wrote (0x[0-9a-f]{{8}}) at word ([0-9]{{1,3}}), "
        rf"expected (0x[0-9a-f]{{8}})(?: or (0x[0-9a-f]{{8}}))? \({rule}, reference [0-9a-f]{{64}}\)",
        probe.reason.partition("\n")[2],
    )
    if (
        probe.name in scalar_operators.NAMED_VECTOR_GROUPS
        and not scalar_operators.named_source(probe.name, probe.source)
    ):
        return False
    words = (
        4
        if probe.name in scalar_operators.FOUR_BLOCKS or probe.name == "swizzle"
        else 1
    )
    if not match or match[1] == match[3] or int(match[2]) >= words * execution.THREADS:
        return False
    return match[4] is None or (
        probe.name in rounded_sums.INPUTS and match[4] not in (match[1], match[3])
    )


def _buffer_reference(probe: _Probe) -> bool:
    """Only the same HLSL shader, module, upload and expected words can explain both failures."""
    dimensions = (
        probe.name in storage_probes.WGSL_DIMENSIONS and probe.language == "wgsl"
    )
    if not (
        probe.runtime == "vulkan-lavapipe"
        and probe.source == "hlsl"
        and probe.category == "method"
        and (dimensions or probe.language in hlsl_texels.TARGETS.get(probe.name, ()))
        and _reference_check(probe.reason, output_only=True)
    ):
        return False
    check = storage_probes.DIMENSION_CHECK if dimensions else hlsl_texels.CHECK
    match = re.fullmatch(
        rf"the native {re.escape(probe.name)} wrote (0x[0-9a-f]{{8}}) at word (0|[1-9][0-9]{{0,3}}), "
        rf"expected (0x[0-9a-f]{{8}}) \({re.escape(check)}, reference [0-9a-f]{{64}}\)",
        probe.reason.partition("\n")[2],
    )
    if not match or match[1] == match[3]:
        return False
    word = int(match[2])
    if dimensions:
        return (word, int(match[3], 16)) in {(0, 7), (0, 13), (1, 4)}
    padding = word >= hlsl_texels.BufferLoad.out_count
    return word < execution.THREADS * execution.WORDS and padding == (
        int(match[3], 16) == execution._UNWRITTEN
    )


def _fragment_reference(probe: _Probe) -> bool:
    """A shared depth failure needs the complete native draw and its fixed vertex shader."""
    return (
        probe.runtime == "vulkan-lavapipe"
        and execution.runs_pair(probe.source, probe.language)
        and _reference_check(probe.reason, output_only=True)
        and execution.vulkan_draws.fragment_reference(
            probe.source,
            probe.language,
            probe.category,
            probe.name,
            probe.reason.partition("\n")[2],
        )
    )


def _mesh_reference(probe: _Probe) -> bool:
    """Require the native Rust draw and its complete point or line receipt."""
    if not (
        probe.mesh_profile
        and probe.source == "rust"
        and probe.category == "graphics"
        and probe.runtime == "vulkan-lavapipe"
        and MESH_PROFILES.get(probe.name) == MESH_POINTS_LINES
        and execution.runs_pair(probe.source, probe.language)
        and supports_vulkan_draw(
            Feature(probe.language, probe.category, probe.name, None, stage="mesh")
        )
        and _reference_check(probe.reason, output_only=True)
    ):
        return False
    match = re.fullmatch(
        r"color 0 pixel \([0-3], [0-3]\) component [0-3]: "
        r"expected (0x[0-9a-f]{8}), observed (0x[0-9a-f]{8}) "
        r"\(mesh reference [0-9a-f]{64}\)",
        probe.reason.partition("\n")[2],
    )
    return bool(match and match[1] != match[2])


def _matrix_references(failures: list[_Probe]):
    """Keep a target marker for each blocked pair, even as other targets recover."""
    candidates = defaultdict(list)
    for probe in failures:
        if (
            _operator_reference(probe)
            or _fragment_reference(probe)
            or _mesh_reference(probe)
            or _buffer_reference(probe)
        ):
            candidates[probe.source, probe.category, probe.name].append(probe)
        else:
            yield probe

    for matched in candidates.values():
        # A different shader, lowering, input, oracle or actual mismatch
        # leaves the conflicting diagnoses with their individual targets.
        same = all(probe.reason == matched[0].reason for probe in matched)
        for probe in matched:
            yield replace(probe, shared_reference=True) if same else probe


def _mesh_recovery(report: dict, rows: list[_Probe]) -> str:
    """Which revision verified both direct draws on the exact compiler profile and device?"""
    stamps = dict(coverage_revisions.sections(report, published=True))
    commit = stamps.get("backends")
    if not commit or not stamps.get("pairs") or commit == stamps["pairs"]:
        return ""
    rust = [row for row in report.get("backends", ()) if row["language"] == "rust"]
    if len(rust) != 2 or not all(row.get("offered") is True for row in rust):
        return ""
    # Keep each entire row so its per-device totals and unique program names can be checked.
    checks = coverage_revisions.verified_checks(
        {"commit": commit, "backends": rust}, commit
    )
    verified = checks.get("probe/", frozenset())
    profile = _rust_validator(MESH_POINTS_LINES)
    if profile and all(
        row.item in verified and replace(row, validation_tool=profile).item in verified
        for row in rows
    ):
        return commit
    return ""


@dataclass(frozen=True)
class _MatrixChecks(Scan):
    direct_reports: dict[str, Finding] = field(kw_only=True)
    recovered_at: dict[str, str] = field(kw_only=True)

    def findings_for(self, managed: dict[str, Issue]) -> list[Finding]:
        """An older matrix may still carry a failure fixed in the newer rows."""
        if not self.create_only:
            return self.findings
        results = []
        for finding in self.findings:
            direct = self.direct_reports.get(finding.key)
            if direct and (issue := managed.get(direct.key)):
                # A completed report alone cannot tell us whether this matrix predates the fix.
                recovered = (
                    issue.state == "closed"
                    and issue.reason == "completed"
                    and LIMITATION not in issue.labels
                    and self.historical_checkout
                    and self.recovered_at.get(finding.key) == self.historical_checkout
                )
                if (
                    (issue.state == "open" or recovered)
                    and LABEL in issue.labels
                    and issue.title == direct.title
                    and issue.body.replace("\r\n", "\n").strip() == direct.body.strip()
                ):
                    continue
            results.append(finding)
        return results


def matrix(
    report: dict, repository: str, *, diagnosed: set[tuple[str, ...]] | None = None
) -> Scan:
    """Group missing toolchains by checker and matrix validation gaps by shader language and runtime."""
    groups: dict[str, list[_Probe]] = defaultdict(list)
    blocked = []
    observed = set()
    seen = {}
    for cell in report.get("pairs", ()):
        source, target = cell["source"], cell["target"]
        for feature, device in execution_verdicts(cell):
            measured = _Probe(
                target,
                "pair",
                feature["name"],
                feature["category"],
                "",
                runtime=device,
                source=source,
                check="runtime",
            )
            observed.add(measured.item)
        executing = _executing(cell)
        # Dawn can produce a mismatch while spirv-val rejects Naga's
        # module on the independent Vulkan path.
        other_device = independently_unrun(cell)
        for feature in cell["features"]:
            reason = _stable(feature.get("detail") or "")
            probe = _Probe(
                cell["target"],
                "pair",
                feature["name"],
                feature["category"],
                reason,
                source=cell["source"],
                reference_compiler=feature.get("reference_compiler", ""),
                mesh_profile=feature.get("rust_profile") == MESH_POINTS_LINES,
            )
            probe.observe_validator(cell, feature, observed, seen)
            if profile := missing_derivative_validator(cell, feature):
                groups[make_key("pair-check", "spirv-val")].append(
                    probe.missing_draw(profile)
                )
                continue
            if tool := timed_out(cell, feature):
                groups[make_key("pair-check", tool)].append(
                    replace(probe, check="timeout", validation_tool=tool)
                )
                continue
            if feature["outcome"] in _MEASURED:
                observed.add(probe.item)
                if (
                    executing
                    and feature.get("unrun")
                    and (
                        feature["outcome"] == "supported"
                        or (feature["category"], feature["name"]) in other_device
                    )
                ):
                    for failure in _missing_checks(
                        cell, feature, probe, observed=observed
                    ):
                        if diagnosed and failure.diagnostic in diagnosed:
                            # Do not open another report or infer a matrix recovery from a row.
                            continue
                        blocked.append(failure)
            elif feature["outcome"] == "untested" and (
                missing := _MISSING.match(reason)
            ):
                groups[make_key("pair-check", missing[1])].append(
                    probe.validation_gap(feature)
                )
            elif feature["outcome"] == "untested" and probe.uniform_failure():
                groups[make_key("pair-check", source, "uniform")].append(
                    replace(probe, check="uniform")
                )
    for failure in _matrix_references(blocked):
        key = make_key("pair-check", failure.checker, "runtime", failure.runtime)
        groups[key].append(failure)
    findings = []
    direct_reports = {}
    recovered_at = {}
    for key, group in sorted(groups.items()):
        finding = _finding(key, group, repository, set(), observed)
        # A receipt identifies the exact draw. Reconstruct both direct
        # directions only when they explain every failure in this group.
        first = group[0]
        if all(
            p.shared_reference
            and _mesh_reference(p)
            and p.diagnostic == first.diagnostic
            for p in group
        ):
            rows = [
                replace(
                    first,
                    language=first.source,
                    source="",
                    direction=direction,
                    shared_reference=False,
                )
                for direction in ("input", "output")
            ]
            direct = make_key("probe", first.source, "runtime", first.runtime)
            direct_reports[key] = _report(direct, rows, repository, set(), set())
            if revision := _mesh_recovery(report, rows):
                recovered_at[key] = revision
        # The old key belongs to the target. Adopt an untouched report
        # only if its exact browser failures recur and the target needs
        # no separate report. Historical scans can omit compiler failures.
        prior = [
            replace(p, shared_reference=False)
            for p in group
            if p.source == "webgl" and p.shared_reference
        ]
        if prior:
            old = make_key("pair-check", prior[0].language, "runtime", prior[0].runtime)
            if old not in groups:
                previous = (_report(old, prior, repository, set(), observed),)
                independent = finding.independent
                if independent:
                    independent = replace(independent, previous=previous)
                finding = replace(finding, previous=previous, independent=independent)
        findings.append(finding)
    return _MatrixChecks(
        "matrix probe checks",
        findings,
        ("pair-check/",),
        "Every affected language pair now has a verdict for these probes.",
        direct_reports=direct_reports,
        recovered_at=recovered_at,
        commit=(report.get("matrix", report) or {}).get("commit") or "",
        observed=observations(observed),
    )


def scan(report: dict, repository: str, *, published: bool = False) -> list[Scan]:
    """Published reports have independent revisions verified together by the daily tracker."""
    available = dict(coverage_revisions.sections(report, published=published))
    # Only suppress duplicates when the corresponding row can report its own failure.
    diagnosed: set[tuple[str, ...]] = set()
    scans = []
    if "backends" in available:
        scans.append(rows(report, repository, diagnosed=diagnosed))
    if "pairs" in available:
        scans.append(matrix(report, repository, diagnosed=diagnosed))
    return scans
