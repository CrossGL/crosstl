"""Run probes and classify each one as supported, refused, wrong or untested."""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import (
    decorations,
    entries,
    execution,
    gles_extensions,
    gles_opencl_exchange,
    gles_opencl_ids,
    gles_opencl_shared,
    glsl_fences,
    linking,
    lowering,
    metal_reflection,
    opencl_atomics,
    opencl_compute,
    opencl_fp64,
    opencl_image_queries,
    opencl_image_texels,
    opencl_wide,
    optix,
    placeholders,
    probes,
    rust_runtime_arrays,
    rustgpu,
    spirv_input,
    tint,
    validators,
    vulkan_emissions,
    vulkan_geometry,
    vulkan_hits,
    vulkan_mesh,
    vulkan_projections,
    vulkan_sampling,
    wgsl_queries,
    wgsl_samples,
)
from .features.spirv import is_core
from .model import PAIR, DirectCompute, Feature, Result, kept_folder
from .semantic import identify, instructions, lower

OUTPUT_BACKENDS = {
    "cuda": "cuda",
    # GLSL ES 3.x, the opengl backend's gles target.
    "gles": "gles",
    "glsl": "opengl",
    "hip": "hip",
    "hlsl": "directx",
    "metal": "metal",
    "mojo": "mojo",
    "opencl": "opencl",
    "rust": "rust",
    "slang": "slang",
    "spirv": "vulkan",
    "webgl": "webgl",
    "wgsl": "wgsl",
}
# The CrossGL dialect (a key of :data:`.probes.DIALECTS`) each language's output probes are written in, when it is not
# plain CrossGL: GLSL ES 3.00 runs no compute kernels.
CROSSGL_DIALECTS = {"webgl": "crossgl-es"}
INPUT_BACKENDS = {
    "cuda": "cuda",
    # GLSL ES 3.x, which the GLSL frontend reads under its #version 3x0 es line.
    "gles": "glsl-es",
    "glsl": "opengl",
    "hip": "hip",
    "hlsl": "directx",
    "metal": "metal",
    "mojo": "mojo",
    "opencl": "opencl",
    "rust": "rust",
    "slang": "slang",
    "spirv": "vulkan",
    "webgl": "webgl",
    "wgsl": "wgsl",
}
# The target a language's probes fall back to when the reference compiler rejects a native probe for its usual target.
# slangc writes invalid SPIR-V for some operations its HLSL target compiles, such as an OpAtomicCompareExchange on
# floats for InterlockedCompareExchangeFloatBitwise, so those are probed for HLSL instead of being left untested.
FALLBACK_TARGETS = {"slang": "hlsl"}


class Refused(Exception):
    pass


class Broken(Exception):
    pass


def _first_line(error: BaseException, scratch: str) -> str:
    text = str(error)
    if scratch:
        text = text.replace(scratch + os.sep, "")
    text = text.strip().splitlines()
    return f"{type(error).__name__}: {text[0][:300] if text else ''}".rstrip(": ")


# How the reference compilers read each native probe, told to the importer that reads it. DXC compiles every HLSL
# probe with -enable-16bit-types (validators.py and lowering.py), under which ``half`` is binary16; without it the
# importer reads ``half`` as DXC does by default, as binary32 (crosstl/backend/DirectX/half_width.py).
SOURCE_OPTIONS = {"directx": {"enable_16bit_types": True}}


def probe_options(feature: Feature) -> dict:
    """Input bindings known to the host, independent of the target and its probe.

    In Metal and OpenCL C the float and normalized probes have identical source.
    A typed Direct3D UAV likewise leaves the pixel format to its view.
    """
    if feature.category != "resource":
        return {}
    if (
        feature.language in ("hlsl", "metal", "opencl")
        and feature.name == "integer-storage-image"
    ):
        return {"storage_image_formats": {"img": "r32ui"}}
    # A Metal float texture and an OpenCL C image take their channel
    # count from the host. Use the scalar view of the read/write fixture.
    if feature.language in ("metal", "opencl") and feature.name in (
        "read-write-image",
        "array-of-images",
    ):
        return {"storage_image_formats": {"img": "r32f"}}
    # HLSL's normalized probe already carries [[vk::image_format("rgba8")]].
    if (
        feature.language in ("metal", "opencl")
        and feature.name == "unorm-storage-image"
    ):
        return {"storage_image_formats": {"img": "rgba8"}}
    return {}


def import_options(source_backend: str, overrides: dict) -> dict:
    """Resolve compiler defaults and per-probe overrides for translation and replay."""
    return {**SOURCE_OPTIONS.get(source_backend, {}), **overrides}


def reported_import_options(language: str, feature: dict) -> dict:
    """Recover settings from the probe definition, never from options in an artifact."""
    probe = Feature(language, feature["category"], feature["name"], None)
    return import_options(INPUT_BACKENDS[language], probe_options(probe))


def translate(
    source: str, suffix: str, backend: str, source_backend: str, **source_options
) -> str:
    """Translate ``source`` with CrossTL, raising :class:`Refused` or :class:`Broken` on failure.

    A failure is a refusal only when it carries a stable diagnostic code, the rule the conformance harness uses
    (``tests/conformance/worker.py``). Any other exception is a translator bug.
    """
    from crosstl import translate as crosstl_translate

    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-") as scratch:
        path = Path(scratch) / ("probe" + suffix)
        path.write_text(source)
        try:
            return crosstl_translate(
                str(path),
                backend=backend,
                source_backend=source_backend,
                format_output=False,
                source_options=import_options(source_backend, source_options) or None,
            )
        except Exception as error:  # noqa: BLE001 - every failure is classified
            code = getattr(error, "project_diagnostic_code", None)
            if isinstance(code, str) and code:
                raise Refused(f"{code}: {_first_line(error, scratch)}") from error
            raise Broken(_first_line(error, scratch)) from error


# A feature's output and input probes both validate its native probe, and a round trip often reproduces a source
# already checked, so a run validates each distinct source once. The verdicts live in a directory shared by the run's
# worker processes: a temporary one, or the one ``CROSSTL_COVERAGE_VERDICTS`` names, which CI carries from one run to
# the next and which holds only the verdicts the latest run used. A verdict is filed under the versions of the tools
# that gave it and the code that ran them, so a kept verdict is reused only for the same check.
VERDICTS = "CROSSTL_COVERAGE_VERDICTS"
_verdicts: str | None = None
# Where ``run --keep`` writes each probe and CrossTL's translations of it; set in each worker process like
# ``_verdicts``.
_kept: str | None = None


def _remember(verdicts: str | None, kept: str | None = None) -> None:
    global _verdicts, _kept
    _verdicts, _kept = verdicts, kept


def _keep(
    feature: Feature, direction: str, language: str, name: str, text: str
) -> None:
    if _kept:
        folder = Path(_kept, kept_folder(language, direction, feature.name))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)


@functools.lru_cache(maxsize=None)
def _checker(language: str, target: str) -> str:
    """The versions of the tools that check ``language`` for ``target``, and a digest of the code that runs them."""
    versions = []
    for tool in validators.toolchain(language, target):
        version = validators.version(tool)
        if tool == "nvcc" and not version:
            # A generic driver banner cannot identify the compiler behind a cached verdict.
            return ""
        versions.append(version)
    code = [
        Path(module.__file__).read_bytes() for module in (validators, rustgpu, tint)
    ]
    if target == "optix":
        versions.append(optix.fingerprint())
        code.append(Path(optix.__file__).read_bytes())
    code.append(tint.SCRIPT.read_bytes())
    return "\n".join(versions + [hashlib.sha256(b"\0".join(code)).hexdigest()])


def _verdict_path(
    language: str, source: str, stage: str, entry: str, target: str
) -> Path | None:
    if not _verdicts or not (checker := _checker(language, target)):
        return None
    digest = hashlib.sha256(
        "\0".join((language, target, stage, entry, checker, source)).encode()
    ).hexdigest()
    return Path(_verdicts, digest)


def _verdict(
    language: str, source: str, stage: str, entry: str, target: str
) -> validators.Verdict:
    path = _verdict_path(language, source, stage, entry, target)
    if path is None:
        return validators.validate(language, source, stage, entry, target)
    try:
        accepted, _, log = path.read_text().partition("\n")
    except FileNotFoundError:
        pass
    except PermissionError:
        # Windows can deny an open while another worker publishes this
        # source. Check it independently and leave the other worker's file alone.
        return validators.validate(language, source, stage, entry, target)
    else:
        # A verdict this run used survives _forget_unused. If the timestamp
        # is locked, losing the entry later only costs a fresh validation.
        try:
            os.utime(path)
        except PermissionError:
            pass
        # A plain positive cache entry cannot establish that the second checker ran.
        tint_pass = language == "wgsl" and accepted == "1+tint"
        return validators.Verdict(accepted == "1" or tint_pass, log, via_tint=tint_pass)
    verdict = validators.validate(language, source, stage, entry, target)
    return _store_verdict(path, language, verdict)


def _store_verdict(
    path: Path, language: str, verdict: validators.Verdict
) -> validators.Verdict:
    if verdict.timed_out:
        return verdict
    # Written aside and renamed, so a worker validating the same source at the same time never reads half a file.
    partial = path.with_suffix(f".{os.getpid()}")
    status = "1" if verdict.accepted else "0"
    if language == "wgsl" and verdict.accepted and verdict.via_tint:
        status = "1+tint"
    partial.write_text(status + "\n" + verdict.log)
    try:
        partial.rename(path)
    except FileExistsError:
        # Windows rename leaves an existing verdict intact. Another worker
        # finished the same check while we were compiling.
        partial.unlink()
    return verdict


def _forget_unused(verdicts: Path, started: float) -> None:
    """Delete the kept verdicts this run did not use, so the directory holds only verdicts for current sources."""
    for path in verdicts.iterdir():
        # One second of slack covers file systems that store whole-second times.
        if path.stat().st_mtime < started - 1:
            path.unlink()


def _validated(
    language: str, source: str, stage: str, entry: str = "", target: str = ""
) -> validators.Verdict:
    verdict = _verdict(language, source, stage, entry, target)
    if verdict.accepted or verdict.timed_out:
        return verdict
    return validators.Verdict(False, validators.first_error(verdict.log, language))


def _timeout_tool(language: str, verdict: validators.Verdict) -> str:
    if not verdict.timed_out:
        return ""
    return (
        "tint"
        if language == "wgsl" and verdict.via_tint
        else validators.TOOLS[language]
    )


def validation_timeout(
    feature: Feature,
    direction: str,
    language: str,
    verdict: validators.Verdict,
    *,
    native: bool = False,
    semantic: str = "",
    partner: Feature | None = None,
) -> Result:
    """Keep the original score, with no compiler verdict or rejected shader to replay."""
    subject = "the native probe" if native else "the translation"
    tool = validators.TOOLS[language]
    return Result(
        feature,
        direction,
        "untested" if native else "wrong",
        f"could not verify {subject}: {verdict.log}",
        "" if native else tool,
        semantic,
        into=language if partner else "",
        partner_target=partner.target if partner else "",
        validation_timeout=_timeout_tool(language, verdict),
    )


def _checked_translation(probe: probes.Probe, backend: str) -> str:
    """Check a CrossGL probe in the target's namespace before crediting a translation.

    A call such as OpenCL's get_fence is valid only on the route that
    declares it. Check the SPIR-V route independently, including its baseline.
    """
    from crosstl import check

    try:
        check(probe.source, backend=backend)
    except Exception as error:  # noqa: BLE001 - every failure is classified
        code = getattr(error, "project_diagnostic_code", None)
        detail = f"CrossGL probe check failed: {_first_line(error, '')}"
        if isinstance(code, str) and code:
            raise Refused(f"{code}: {detail}") from error
        raise Broken(detail) from error
    return translate(probe.source, probe.suffix, backend, "cgl")


def _row_target(feature: Feature, language: str) -> str:
    if feature.language == language and glsl_fences.applies(feature):
        return validators.GLSL_TREE
    return feature.target


def _native_verdict(
    feature: Feature, language: str, source: str, entry: str, *, direct: bool = False
) -> tuple[Feature, validators.Verdict]:
    """The reference compiler's verdict on ``feature``'s native probe ``source``, and the feature as it is probed.

    A probe the compiler rejects for the feature's usual target is retried for the language's
    :data:`FALLBACK_TARGETS` entry; when that target accepts it, the feature is probed for that target from then on.
    Otherwise the verdict for the usual target stands.
    """
    target = _row_target(feature, language) if direct else feature.target
    verdict = _validated(language, source, feature.stage, entry, target)
    # naga 30 lacks subgroupElect. Only the original WGSL reference can use Tint on its own, and only
    # for that diagnostic. Generated WGSL must still pass both compilers, even on this round trip.
    if (
        language == "wgsl"
        and feature.name == "subgroupElect"
        and not verdict.accepted
        and verdict.log == tint.NAGA_ELECTION_ERROR
        and tint.command()
    ):
        with tempfile.TemporaryDirectory(prefix="crosstl-tint-") as scratch:
            Path(scratch, "probe.wgsl").write_text(source, encoding="utf-8")
            return feature, replace(
                validators.run([*tint.command(), "probe.wgsl"], scratch), via_tint=True
            )
    fallback = FALLBACK_TARGETS.get(language, "")
    if (
        verdict.accepted
        or feature.target
        or not fallback
        or not validators.available(language, fallback)
    ):
        return feature, verdict
    retried = _validated(language, source, feature.stage, entry, fallback)
    if retried.accepted:
        return replace(feature, target=fallback), retried
    return feature, verdict


def _webgl_struct_probe(
    feature: Feature,
    language: str,
    *,
    fragment_color: str = "",
    output_reference: bool = False,
) -> probes.Probe | None:
    """WebGL permits selecting a scalar member of a structure assignment, but not a structure."""
    if language == "webgl" and feature == Feature(
        "webgl", "control-flow", "struct-conditional", None, group=feature.group
    ):
        from .templates.values import BRANCHED_PAIR, WEBGL_PAIR

        pair = BRANCHED_PAIR if output_reference else WEBGL_PAIR
        dialect = probes.DIALECTS[language]
        source = dialect.kernel(
            [("float", "fin"), ("int", "iin"), ("float", "outp")],
            pair.body.splitlines(),
            declarations=pair.declarations.splitlines(),
            fragment_color=fragment_color,
        )
        return probes.Probe(language, source, dialect.entry, dialect.suffix)
    return None


def _webgl_probe(
    feature: Feature, language: str, *, output_reference: bool
) -> probes.Probe:
    """Use legal structure selection for the browser without changing the CrossGL source."""
    from . import webgl

    color = webgl.projection(feature)
    if selection := _webgl_struct_probe(
        feature, language, fragment_color=color, output_reference=output_reference
    ):
        return selection
    if color:
        return probes.build(feature, language, fragment_color=color)
    return probes.build(feature, language)


def _row_probe(feature: Feature, language: str) -> probes.Probe:
    """Build a direct input or output probe. Pairs and IR comparisons keep the original templates."""
    if language in ("opencl", "crossgl") and (
        opencl_wide.supports(feature) or opencl_image_queries.keep_high_word(feature)
    ):
        return probes.build(feature, language, keep_high_word=True)
    if feature.language == "gles" and language in ("gles", "crossgl"):
        from . import (
            gles_control,
            gles_fragment_textures,
            gles_fragments,
            gles_geometry,
            gles_shared,
        )

        if gles_geometry.emission(feature):
            from .templates.primitives import gles_emission

            return replace(
                probes.build(feature, language),
                source=gles_emission(feature.name, language),
            )

        if gles_fragments.pipeline(feature):
            from .templates.pipeline import gles_pipeline

            return replace(
                probes.build(feature, language),
                source=gles_pipeline(feature.name, language),
            )

        if gles_control.accepts(feature):
            from .templates.tessellation import gles_control as control_source

            return replace(
                probes.build(feature, language),
                source=control_source(feature.name, language),
            )

        dialect = probes.DIALECTS[language]
        if gles_fragments.derivative(feature):
            source = gles_fragments.derivative_source(feature.name, dialect)
        elif gles_fragments.interpolant(feature):
            source = gles_fragments.interpolation_source(feature.name, dialect)
        elif gles_fragment_textures.accepts(feature):
            source = gles_fragment_textures.source(feature.name, dialect)
        else:
            source = None
        if source:
            return probes.Probe(
                language,
                source,
                dialect.entry,
                dialect.fragment_suffix or dialect.suffix,
            )
        if gles_shared.accepts(feature):
            source = gles_shared.source(feature.name, dialect)
            return probes.Probe(language, source, dialect.entry, dialect.suffix)
    if language in ("opencl", "crossgl") and opencl_fp64.supports(feature):
        dialect = probes.DIALECTS[language]
        source, reads = opencl_fp64.kernel(feature, dialect)
        return probes.Probe(language, source, dialect.entry, dialect.suffix, reads)
    if feature.language == "webgl" and language in ("webgl", "crossgl-es"):
        return _webgl_probe(feature, language, output_reference=False)
    return probes.build(feature, language)


def _output_reference(feature: Feature, language: str) -> probes.Probe:
    if language == "wgsl" and (query := wgsl_queries.reference(feature)):
        return query
    if feature.language == language == "webgl":
        return _webgl_probe(feature, language, output_reference=True)
    return _row_probe(feature, language)


def _output_verdict(
    feature: Feature, language: str
) -> tuple[Feature, probes.Probe | None, validators.Verdict | None]:
    """Keep the native source alongside its compiler evidence, including timeouts."""
    if language not in probes.DIALECTS or not validators.available(
        language, feature.target
    ):
        return feature, None, None
    try:
        native = _output_reference(feature, language)
    except probes.ProbeError:
        return feature, None, None
    _keep(feature, "output", language, "native" + native.suffix, native.source)
    feature, verdict = _native_verdict(
        feature, language, native.source, native.entry, direct=True
    )
    return feature, native, verdict


def _runs(feature: Feature, language: str) -> bool:
    """Whether :mod:`.execution` can run ``feature``'s probes in ``language``, or :mod:`.linking` link them."""
    if feature.language == language and (
        execution.vulkan_draws.supports(feature) or vulkan_sampling.supports(feature)
    ):
        return True
    return (feature.stage == "compute" and execution.runs(language)) or linking.links(
        feature, language
    )


def _missing_validator(language: str, target: str) -> str:
    tool = validators.missing(language, target) or validators.TOOLS[language]
    if tool == optix.INCLUDE:
        return f"needs the OptiX SDK headers in {optix.INCLUDE}"
    return f"{tool} is not installed"


def _es_fence_exchange(row: Result) -> Result:
    """Supplement the one-invocation program without replacing either checked shader."""
    from . import gles_fences

    f = row.feature
    native = gles_fences.source(f.name, probes.DIALECTS["gles"])
    _keep(f, row.direction, "gles", "exchange.comp", native)
    try:
        if row.direction == "input":
            crossgl = translate(
                native, ".comp", "cgl", INPUT_BACKENDS["gles"], **probe_options(f)
            )
        else:
            crossgl = gles_fences.source(f.name, probes.DIALECTS["crossgl"])
        _keep(f, row.direction, "gles", "exchange.cgl", crossgl)
        if row.direction == "input":
            translated = translate(crossgl, ".cgl", OUTPUT_BACKENDS["gles"], "cgl")
        else:
            probe = probes.Probe("crossgl", crossgl, "main", ".cgl")
            translated = _checked_translation(probe, OUTPUT_BACKENDS["gles"])
    except (Broken, Refused) as error:
        return replace(row, unrun=f"the fence exchange did not translate\n{error}")
    _keep(f, row.direction, "gles", "translated-exchange.comp", translated)
    return replace(row, companion_sources=(native, translated))


def _check_glsl_fence(result: Result, text: str, *, native: bool) -> Result | None:
    """A missing reference cannot prove a translation lost a fence."""
    name = result.feature.name
    ordered = glsl_fences.ordered(name, text, native=native)
    if ordered:
        return None
    if native or ordered is None:
        subject = "the native probe" if native else "the translation"
        reason = (
            f"missing {name} in main"
            if ordered is False
            else "no recognized glslang intermediate tree"
        )
        return replace(
            result,
            outcome="untested",
            validator="",
            detail=f"{glsl_fences.UNKNOWN} {subject}: {reason}",
        )
    prefix = "after the round trip: " if result.direction == "input" else ""
    return replace(
        result,
        outcome="wrong",
        detail=(
            f"{prefix}{decorations.LOSES} the memory ordering of {name}\n"
            "The glslang intermediate tree for main lacks a sufficient fence before the store."
        ),
    )


def _opencl_workgroup(direct: DirectCompute, direction: str) -> DirectCompute:
    """Keep the original checked row and independently port the second workgroup program."""
    f = direct.feature
    exchange = f.name in gles_opencl_shared.GROUPS
    native = (
        gles_opencl_exchange.companion(f.name, probes.DIALECTS["opencl"])
        if exchange
        else gles_opencl_ids.larger_group(direct, "opencl")
    )
    if not native:
        return replace(direct, error="missing workgroup layout or address")
    _keep(f, direction, "opencl", "workgroup.cl", native)
    check = _validated("opencl", native, "compute", "probe")
    if not check.accepted:
        return replace(direct, error=f"native compiler: {check.log}")
    try:
        if direction == "input":
            source = translate(native, ".cl", "cgl", "opencl", **probe_options(f))
            _keep(f, direction, "opencl", "workgroup.cgl", source)
            translated = translate(source, ".cgl", "opencl", "cgl")
        else:
            probe = _row_probe(f, "crossgl")
            source = (
                gles_opencl_exchange.companion(f.name, probes.DIALECTS["crossgl"])
                if exchange
                else gles_opencl_ids.larger_group(probe, "crossgl")
            )
            if not source:
                return replace(
                    direct, error="missing CrossGL workgroup layout or address"
                )
            _keep(f, direction, "opencl", "workgroup.cgl", source)
            translated = _checked_translation(replace(probe, source=source), "opencl")
    except (probes.ProbeError, Refused, Broken) as error:
        return replace(direct, error=str(error))
    _keep(f, direction, "opencl", "translated-workgroup.cl", translated)
    check = _validated("opencl", translated, "compute")
    if not check.accepted:
        return replace(direct, error=f"target compiler: {check.log}")
    # The two reference sources also bound the translated memory accesses.
    templates = (direct.source, native) if exchange else ()
    return replace(direct, companion=(native, translated), target_templates=templates)


def _with_sources(
    result: Result,
    native: str,
    translated: str,
    original: validators.Verdict | None,
    generated: validators.Verdict,
) -> Result:
    if glsl_fences.applies(result.feature):
        gap = _check_glsl_fence(
            result, original.log if original and original.accepted else "", native=True
        ) or _check_glsl_fence(
            result, generated.log if generated.accepted else "", native=False
        )
        if gap:
            return gap
        if result.feature.language == "gles":
            return _es_fence_exchange(replace(result, sources=(native, translated)))
    if result.feature.language == "opencl" and (
        detail := opencl_compute.output_difference(native, translated, result.feature)
    ):
        prefix = "after the round trip: " if result.direction == "input" else ""
        return replace(
            result, outcome="wrong", detail=f"{prefix}{entries.OUTPUT}\n{detail}"
        )
    if vulkan_sampling.supports(result.feature):
        if not original or not original.accepted or not generated.accepted:
            return replace(
                result, unrun="Sampling requires both original Rust compiler checks"
            )
        return _sample_sources(result, native, translated)
    if opencl_compute.retain_source(result.feature):
        if not original or not original.accepted or not generated.accepted:
            return result
        direct = DirectCompute(result.feature, native)
        if opencl_compute.companion_label(result.feature.name):
            direct = _opencl_workgroup(direct, result.direction)
        return replace(result, sources=(native, translated), direct=direct)
    row = _graphics_sources(result, native, translated)
    if execution.opengl_sampler_pairs.direct(row):
        return _sampler_draw(row)
    return row


def _graphics_sources(result: Result, native: str, translated: str) -> Result:
    """Keep both original programs and require the visible companion when applicable."""
    if (
        result.feature.name in vulkan_emissions.FEATURES
        and execution.vulkan_draws.accepts(result)
    ):
        from .templates.primitives import emission_source

        # The ordinary validation probe calls the function without a position.
        # Run both translations of a separate draw after those checks succeed.
        draw = _draw_sources(
            result, "geometry", "geometry emission", emission_source, "", ""
        )
        # Link the original GLSL probes, even if the draw is unavailable.
        return replace(
            draw, sources=(native, translated), companion_sources=draw.sources
        )
    if result.feature.name in vulkan_hits.QUERIES and execution.vulkan_draws.accepts(
        result
    ):
        from .templates import rays

        return _draw_sources(
            result, "closest-hit", result.feature.name, rays.hit_query, "", ""
        )
    mesh = result.feature.name in vulkan_mesh.WITH_CONTROL
    strip = result.feature.name in vulkan_geometry.STRIPS
    companion = execution.vulkan_draws.FRAGMENT_CONTROLS.get(result.feature.name)
    if ((mesh or strip or companion) and execution.vulkan_draws.accepts(result)) or (
        strip and execution.gles_vulkan_pairs.accepts(result)
    ):
        from .templates import meshes, pipeline, primitives

        if mesh:
            label, build = "visible triangle", meshes.visible_source
        elif strip:
            label, build = "visible strip", primitives.visible_source
        else:
            label = companion.replace("-", " ")
            build = (
                pipeline.early_discard
                if result.feature.name == execution.vulkan_draws.EARLY
                else pipeline.helper_lanes
            )
        control = _draw_sources(
            result,
            result.feature.stage,
            label,
            build,
            result.feature.target,
            result.partner_target if result.into else result.feature.target,
        )
        if not control.sources:
            return control
        if mesh:
            result = replace(result, visible_mesh=control.sources)
        else:
            # Keep the same feature key. Both original programs must still run.
            result = replace(result, companion_sources=control.sources)
    return replace(result, sources=(native, translated))


def _sample_sources(row, native, translated):
    """Preserve both ordinary Rust checks before selecting the device profile."""
    profile = vulkan_sampling.profile(row.feature.name)
    for role, source in (("native", native), ("translated", translated)):
        checked = _validated("rust", source, "fragment", "", profile)
        if not checked.accepted:
            return replace(
                row, unrun=f"Cannot validate {role} Rust sampling draw\n{checked.log}"
            )
    build = functools.partial(vulkan_sampling.gradient, probes.DIALECTS)
    extra = _draw_sources(row, "fragment", "sampling gradient", build, profile, profile)
    if not extra.sources:
        return extra
    return replace(extra, sources=(native, translated), companion_sources=extra.sources)


def _sampler_draw(row: Result) -> Result:
    """Retain both storage programs and independently translate their varying UV companion."""
    from . import gles_fragment_textures as textures

    f = row.feature
    native = textures.source(f.name, probes.DIALECTS["glsl"])
    _keep(f, row.direction, "glsl", "gradient.frag", native)
    verdict = _validated("glsl", native, "fragment", "main")
    if not verdict.accepted:
        return replace(
            row, unrun=f"the native gradient failed validation\n{verdict.log}"
        )
    try:
        if row.direction == "input":
            crossgl = translate(
                native, ".frag", "cgl", INPUT_BACKENDS["glsl"], **probe_options(f)
            )
        else:
            crossgl = textures.source(f.name, probes.DIALECTS["crossgl"])
        _keep(f, row.direction, "glsl", "gradient.cgl", crossgl)
        if row.direction == "output":
            probe = probes.Probe("crossgl", crossgl, "main", ".cgl")
            translated = _checked_translation(probe, OUTPUT_BACKENDS["glsl"])
        else:
            translated = translate(crossgl, ".cgl", OUTPUT_BACKENDS["glsl"], "cgl")
    except (Broken, Refused) as error:
        return replace(row, unrun=f"the gradient probe did not translate\n{error}")
    _keep(f, row.direction, "glsl", "translated-gradient.frag", translated)
    verdict = _validated("glsl", translated, "fragment")
    if not verdict.accepted:
        return replace(
            row, unrun=f"the translated gradient failed validation\n{verdict.log}"
        )
    return replace(row, sampler_colors=(native, translated))


def _has_projection(feature: Feature) -> bool:
    return vulkan_projections.supports(feature) or wgsl_samples.supports(feature)


def _varying_draw(result: Result) -> Result:
    """Check an additional, race-free projection after the ordinary row has passed."""
    feature = result.feature
    language = feature.language
    family = (
        wgsl_samples
        if wgsl_samples.accepts(result)
        else vulkan_projections.family(feature)
    )
    operation = family.LABEL
    target = vulkan_projections.profile(language, feature.name)
    into = result.into or language
    partner = vulkan_projections.counterpart(language, feature.name, into)
    profile = vulkan_projections.profile(into, partner)
    return _draw_sources(result, "fragment", operation, family.source, target, profile)


def _draw_sources(result, stage, operation, build, target, profile):
    """Compile a separate projection through the same input, output or pair path."""
    feature = result.feature
    language = feature.language
    into = result.into or language
    suffix = validators.suffix(language, stage)

    def keep(name, source):
        folder = f"to-{into}" if result.direction == PAIR else result.direction
        _keep(feature, folder, language, "draw-" + name, source)

    native = build(feature)
    if language == "spirv":
        keep("basis" + validators.suffix("glsl", stage), native)
        if not lowering.can_lower("glsl"):
            return replace(
                result,
                unrun=f"a SPIR-V {operation} draw requires glslangValidator and spirv-dis",
            )
        native, reason = lowering.lower(
            "glsl",
            native,
            "main",
            stage=stage,
            debug=False,
            keep_bindings=True,
            # Keep the IDs the regular SPIR-V input probe uses for mesh import.
            raw_ids=stage != "mesh",
        )
        if not native:
            return replace(result, unrun=f"no native {operation} draw: {reason}")
    keep("native" + suffix, native)
    checked = _validated(language, native, stage, "main", target)
    if wgsl_samples.accepts(result):
        # Keep the original storage verdict, but the draw still needs both compilers.
        result = replace(
            result,
            tint_checked=result.tint_checked and checked.accepted and checked.via_tint,
            validation_timeout=_timeout_tool(language, checked),
        )
    if not checked.accepted:
        reason = "could not verify" if checked.timed_out else "invalid"
        return replace(result, unrun=f"{reason} native {operation} draw: {checked.log}")
    try:
        if result.direction == PAIR:
            translated = translate(
                native,
                suffix,
                OUTPUT_BACKENDS[into],
                INPUT_BACKENDS[language],
                **probe_options(feature),
            )
        else:
            if result.direction == "input":
                crossgl = translate(
                    native,
                    suffix,
                    "cgl",
                    INPUT_BACKENDS[language],
                    **probe_options(feature),
                )
            else:
                crossgl = build(feature, crossgl=True)
            keep("probe.cgl", crossgl)
            translated = translate(crossgl, ".cgl", OUTPUT_BACKENDS[language], "cgl")
    except (Refused, Broken) as error:
        outcome = "refused" if isinstance(error, Refused) else "wrong"
        return replace(result, outcome=outcome, detail=f"{operation} draw: {error}")
    keep("translated" + validators.suffix(into, stage), translated)
    checked = _validated(into, translated, stage, "", profile)
    if not checked.accepted:
        return replace(
            result,
            outcome="wrong",
            detail=f"{operation} draw: {checked.log}",
            validation_timeout=_timeout_tool(into, checked),
        )
    return replace(
        result,
        feature=replace(feature, target=target),
        partner_target=profile if result.direction == PAIR else "",
        tint_checked=result.tint_checked and checked.via_tint,
        sources=(native, translated),
    )


def run_output(feature: Feature, language: str) -> Result:
    driver, translated = None, ""
    tint_checked = False
    semantic, _ = lower(feature)

    def result(outcome: str, detail: str = "") -> Result:
        tool = validators.TOOLS[language] if outcome in ("supported", "wrong") else ""
        verdict = Result(
            feature,
            "output",
            outcome,
            detail,
            tool,
            semantic,
            tint_checked=tint_checked,
        )
        return driver.judge(verdict, translated) if driver else verdict

    probe, refusal = None, ""
    try:
        probe = _row_probe(feature, CROSSGL_DIALECTS.get(language, "crossgl"))
    except probes.NoSpelling as error:
        refusal = str(error)
    except probes.ProbeError as error:
        return result("untested", str(error))
    else:
        _keep(feature, "output", language, "probe" + probe.suffix, probe.source)
    # As in the input row, a feature the target's compiler rejects in its own probe is untested, even when CrossGL
    # has no spelling for it: the target lacks the feature, so a refusal would not be a gap of CrossTL's.
    probed, reference, original = _output_verdict(feature, language)
    if original and not original.accepted:
        if original.timed_out:
            return validation_timeout(
                probed, "output", language, original, native=True, semantic=semantic
            )
        driver = gles_extensions.retry(feature, language, original.log)
        if not driver:
            return result("untested", f"the probe itself is rejected: {original.log}")
    if probe is None:
        return result("refused", refusal)
    # The semantic id stays the one :func:`.semantic.lower` found for the usual target.
    feature = probed
    try:
        translated = _checked_translation(probe, OUTPUT_BACKENDS[language])
    except Refused as error:
        return result("refused", str(error))
    except Broken as error:
        return result("wrong", str(error))
    _keep(
        feature,
        "output",
        language,
        "translated" + validators.suffix(language, feature.stage),
        translated,
    )
    if not validators.available(language, feature.target):
        return result("untested", _missing_validator(language, feature.target))
    if feature.target == "optix" and optix.query(translated) != feature.name:
        return result("wrong", f"translation lost the {feature.name} traversal query")
    verdict = _validated(
        language, translated, feature.stage, "", _row_target(feature, language)
    )
    if verdict.timed_out:
        return validation_timeout(
            feature, "output", language, verdict, semantic=semantic
        )
    if not verdict.accepted and not (driver and driver.unsupported(verdict.log)):
        return result("wrong", verdict.log)
    tint_checked = language == "wgsl" and validators.tint_passed(original, verdict)
    comment = placeholders.placeholder(translated)
    if comment:
        return result("wrong", placeholders.detail(comment))
    lost = entries.missing(
        language, feature.stage, translated, probe=probe.source
    ) or decorations.lost(feature, language, translated)
    if lost:
        return result("wrong", lost)
    if language == "spirv":
        missing = spirv_input.missing_struct_result(
            feature, translated
        ) or spirv_input.ignores_nan(feature, translated)
        if missing:
            return result("wrong", missing)
    # The Metal host checks graphics interfaces through reflection (tools/coverage/metal_reflection.py).
    moved = (
        metal_reflection.output_difference(feature, translated)
        if language == "metal"
        else ""
    )
    if moved:
        return result("wrong", moved)
    if not driver and language == feature.language and _has_projection(feature):
        return _varying_draw(result("supported"))
    if not driver and _runs(feature, language):
        try:
            if language == "spirv":
                native = spirv_input.build(feature)
            elif reference and (
                glsl_fences.applies(feature)
                or vulkan_sampling.supports(feature)
                or opencl_compute.retain_source(feature)
            ):
                # Use exactly the program that supplied the successful compiler verdict.
                native = reference
            else:
                native = _output_reference(feature, language)
        except probes.ProbeError:
            return result("supported")
        # A CrossGL probe that calls a counterpart overload runs only if it reads its inputs like the native probe; it
        # links either way.
        if (
            not feature.counterpart
            or native.reads == probe.reads
            or (
                language == "opencl"
                and opencl_atomics.same_storage(feature, native.reads, probe.reads)
            )
            or (
                language == "rust"
                and rust_runtime_arrays.same_storage(feature, native.reads, probe.reads)
            )
            or linking.links(feature, language)
        ):
            row = result("supported")
            if language == "opencl":
                row.storage_format = opencl_image_texels.storage_format(
                    feature, probe.source
                )
            return _with_sources(row, native.source, translated, original, verdict)
    return result("supported")


def expressed(feature: Feature, language: str, semantic: str) -> str:
    """``"spirv"`` when CrossTL translates ``feature``'s CrossGL probe to SPIR-V that spirv-val accepts, that keeps the
    feature's anchors (:mod:`.decorations`), and whose call lowers to ``semantic``, the id of the native probe: the
    translation's instructions beyond those of the CrossGL baseline probe's translation (:func:`.semantic.identify`).
    Empty otherwise, and for SPIR-V itself, constructs and features without an id.

    It shows that CrossGL expresses a feature whose own language's generator fails, so the CrossGL IR row (:mod:`.ir`)
    does not count that generator's bugs as IR gaps; the language's own row still does.
    """
    if (
        language == "spirv"
        or not semantic
        or semantic.startswith("construct:")
        or not validators.available("spirv")
    ):
        return ""
    try:
        probe = probes.build(feature, "crossgl")
        baseline = probes.build(feature, "crossgl", baseline=True)
        translated = _checked_translation(probe, OUTPUT_BACKENDS["spirv"])
        reference = _checked_translation(baseline, OUTPUT_BACKENDS["spirv"])
    except (probes.ProbeError, Refused, Broken):
        return ""
    _keep(feature, "output", language, "translated-spirv.spvasm", translated)
    if identify(instructions(translated), instructions(reference)) != semantic:
        return ""
    if not _validated("spirv", translated, feature.stage).accepted:
        return ""
    return "" if decorations.lost(feature, "spirv", translated) else "spirv"


def _encodes_otherwise(feature: Feature) -> bool:
    """Whether CrossTL's SPIR-V generator writes a core instruction's operation without the instruction, as it
    writes ``isnan`` as a test of the exponent bits: its translation of the feature's own CrossGL probe lacks the
    instruction too. A round trip that drops it is then judged by its validation and execution, as the output row is.
    """
    if not is_core(feature):
        return False
    try:
        probe = probes.build(feature, "crossgl")
        direct = _checked_translation(probe, OUTPUT_BACKENDS["spirv"])
    except (probes.ProbeError, Refused, Broken):
        return False
    return bool(spirv_input.dropped(feature, direct))


def run_input(feature: Feature, language: str) -> Result:
    driver, translated = None, ""
    tint_checked = False

    def result(outcome: str, detail: str = "") -> Result:
        tool = validators.TOOLS[language] if outcome in ("supported", "wrong") else ""
        verdict = Result(
            feature, "input", outcome, detail, tool, tint_checked=tint_checked
        )
        return driver.judge(verdict, translated) if driver else verdict

    try:
        if language == "spirv":
            probe = spirv_input.build(feature)
        else:
            probe = _row_probe(feature, language)
    except probes.ProbeError as error:
        return result("untested", str(error))
    _keep(feature, "input", language, "probe" + probe.suffix, probe.source)
    if not validators.available(language, feature.target):
        return result("untested", _missing_validator(language, feature.target))
    feature, native = _native_verdict(
        feature, language, probe.source, probe.entry, direct=True
    )
    if native.timed_out:
        return validation_timeout(feature, "input", language, native, native=True)
    if not native.accepted:
        driver = gles_extensions.retry(feature, language, native.log)
        if not driver:
            return result("untested", f"the probe itself is rejected: {native.log}")
    backend = INPUT_BACKENDS[language]
    try:
        crossgl = translate(
            probe.source, probe.suffix, "cgl", backend, **probe_options(feature)
        )
        _keep(feature, "input", language, "crossgl.cgl", crossgl)
        if entries.empty_import(crossgl):
            if comment := placeholders.placeholder(crossgl):
                return result(
                    "wrong", placeholders.detail(comment, "after the round trip: ")
                )
            return result("wrong", entries.EMPTY_IMPORT)
        translated = translate(crossgl, ".cgl", OUTPUT_BACKENDS[language], "cgl")
    except Refused as error:
        return result("refused", str(error))
    except Broken as error:
        return result("wrong", str(error))
    _keep(
        feature,
        "input",
        language,
        "translated" + validators.suffix(language, feature.stage),
        translated,
    )
    if feature.target == "optix" and optix.query(translated) != feature.name:
        return result("wrong", f"translation lost the {feature.name} traversal query")
    verdict = _validated(
        language, translated, feature.stage, "", _row_target(feature, language)
    )
    if verdict.timed_out:
        return validation_timeout(feature, "input", language, verdict)
    if not verdict.accepted and not (driver and driver.unsupported(verdict.log)):
        return result("wrong", f"after the round trip: {verdict.log}")
    tint_checked = language == "wgsl" and validators.tint_passed(native, verdict)
    # A placeholder in the CrossGL import is gone from the translation back, which writes only its neutral value.
    comment = placeholders.placeholder(crossgl) or placeholders.placeholder(translated)
    if comment:
        return result("wrong", placeholders.detail(comment, "after the round trip: "))
    lost = entries.missing(language, feature.stage, translated, probe=probe.source)
    if lost:
        return result("wrong", f"after the round trip: {lost}")
    lost = spirv_input.dropped(feature, translated) if language == "spirv" else ""
    if lost and not _encodes_otherwise(feature):
        return result("wrong", lost)
    lost = decorations.lost(feature, language, translated, imported=language)
    if lost:
        return result("wrong", f"after the round trip: {lost}")
    # A Metal graphics round trip that moves a binding, a vertex attribute or a stage value
    # still validates; its entry points must keep the interface of the probe's (tools/coverage/metal_reflection.py).
    moved = (
        metal_reflection.round_trip_difference(probe.source, translated)
        if language == "metal"
        else ""
    )
    if moved:
        return result("wrong", f"after the round trip: {moved}")
    if not driver and language == feature.language and _has_projection(feature):
        return _varying_draw(result("supported"))
    if not driver and _runs(feature, language):
        return _with_sources(
            result("supported"), probe.source, translated, native, verdict
        )
    return result("supported")


def _job(job: tuple) -> Result:
    feature, direction, language, *partner = job
    # A cell's files sit under its source language, in the folder of its target (:func:`.pairs.run_pair`).
    owner, folder = (
        (feature.language, f"to-{language}")
        if direction == PAIR
        else (language, direction)
    )
    if _kept:
        # Files an earlier run kept for this probe would sit beside this run's as if they belonged to it.
        shutil.rmtree(
            Path(_kept, kept_folder(owner, folder, feature.name)),
            ignore_errors=True,
        )
    if direction == PAIR:
        # Imported here because :mod:`.pairs` builds on this module.
        from . import pairs

        return pairs.run_pair(feature, feature.language, language, *partner)
    if direction == "input":
        return run_input(feature, language)
    result = run_output(feature, language)
    if result.outcome not in ("wrong", "refused"):
        return result
    route = expressed(feature, language, result.semantic)
    return replace(result, expressed=route) if route else result


def run(
    jobs: list[tuple],
    workers: int | None = None,
    keep: Path | None = None,
) -> list[Result]:
    """Run every ``(feature, direction, language)`` job; results come back in job order.

    A translation matrix job is ``(feature, PAIR, target, partner)``: it translates ``feature``'s native probe into
    ``target`` and checks it as ``partner``, ``target``'s feature of the same semantic key (:func:`.pairs.run_pair`).
    With ``keep``, each job writes its probe and CrossTL's translations of it to the job's :func:`.model.kept_folder`
    under ``keep``.
    """
    workers = workers or min(8, os.cpu_count() or 1)
    kept = str(keep) if keep else None
    lasting = os.environ.get(VERDICTS)
    if not lasting:
        with tempfile.TemporaryDirectory(
            prefix="crosstl-coverage-verdicts-"
        ) as verdicts:
            return _run_jobs(jobs, workers, verdicts, kept)
    Path(lasting).mkdir(parents=True, exist_ok=True)
    started = time.time()
    results = _run_jobs(jobs, workers, lasting, kept)
    _forget_unused(Path(lasting), started)
    return results


def _batches(jobs):
    # Matrix jobs come in target order. Place all uses of one SPIR-V
    # source on a single worker, keeping the usual groups of four elsewhere.
    groups = {}
    for index, job in enumerate(jobs):
        feature = job[0]
        key = feature.key if feature.language == "spirv" else index // 4
        groups.setdefault(key, []).append((index, job))
    return groups.values()


def _batch(indexed):
    with spirv_input.reuse_glsl():
        return [(index, _job(job)) for index, job in indexed]


def _run_jobs(
    jobs: list[tuple], workers: int, verdicts: str, kept: str | None
) -> list[Result]:
    if workers == 1 or len(jobs) < 2:
        _remember(verdicts, kept)
        try:
            with spirv_input.reuse_glsl():
                return [_job(job) for job in jobs]
        finally:
            _remember(None)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_remember, initargs=(verdicts, kept)
    ) as pool:
        if not any(job[0].language == "spirv" for job in jobs):
            return list(pool.map(_job, jobs, chunksize=4))
        measured = {}
        for batch in pool.map(_batch, _batches(jobs)):
            measured.update(batch)
        return [measured[index] for index in range(len(jobs))]
