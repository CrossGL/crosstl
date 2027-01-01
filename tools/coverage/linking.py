"""Link supported GLSL, GLSL ES and WebGL probes in a real OpenGL or OpenGL ES context.

glslang checks one shader at a time. A driver compiles a shader with its own front end and checks at link time
what a lone compile does not:
a geometry shader must declare its input primitive, a tessellation evaluation shader its primitive mode and a
tessellation control shader its output patch size (OpenGL 4.6, section 7.3, "Program Objects", and OpenGL ES 3.2,
section 7.3), and the program must fit the driver's resource limits. So where Mesa's EGL can create the context, the
native probe and CrossTL's translation of every supported probe of :data:`CONTEXTS` are compiled and linked there:

- GLSL in an OpenGL 4.5 core context, the version llvmpipe implements, which :func:`.execution.runnable` lowers a
  GLSL 4.60 shader to. Compute probes run in :mod:`.execution` instead, so only the graphics stages link here.
- GLSL ES and WebGL in an OpenGL ES 3.2 context, every stage: a WebGL 2 shader is GLSL ES 3.00, which OpenGL ES 3.2
  compiles, and a WebGL probe is a vertex or fragment shader (:func:`.validators.suffix`). The compute pass calls
  :func:`readbacks` for eligible GLSL ES compute and graphics probes before the remaining probes link.

Each probe holds one stage, and links on its own as a separable program (OpenGL 4.6 and OpenGL ES 3.2, section 7.4,
"Program Pipeline Objects"), so no other stage has to be written for it. The ray tracing, mesh and task stages, and
GLSL written for Vulkan, have no OpenGL counterpart on llvmpipe; they keep their validation result.

A translation that the driver rejects, or that fails to link, where the native probe of the same feature links, is
wrong. A native probe that does not link, as one that needs an extension llvmpipe lacks does not, leaves the result
unlinked with the reason in ``unrun``, and so does a translation the driver compiles only at a lower version than it
declares. Each context is made in a process of its own (``python -m tools.coverage.linking``), and llvmpipe is forced
(``LIBGL_ALWAYS_SOFTWARE``), so the verdict does not depend on the host's GPU and a driver crash costs only the probe
it was linking.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .model import DEFAULT_WORKERS, Result

# The context each language's probes link in: the EGL API, its version and whether it is a core profile.
CONTEXTS = {
    "glsl": ("opengl", 4, 5),
    "gles": ("opengles", 3, 2),
    "webgl": ("opengles", 3, 2),
}
# The stages each API links, with the shader object type of each (OpenGL 4.6, table 7.1).
SHADER_TYPES = {
    "vertex": 0x8B31,
    "fragment": 0x8B30,
    "geometry": 0x8DD9,
    "tessellation-control": 0x8E88,
    "tessellation-evaluation": 0x8E87,
    "compute": 0x91B9,
}
# How each language's probes are compiled: WebGL's every stage but vertex is a fragment shader (:func:`.validators.suffix`).
_WEBGL_STAGES = {"vertex": "vertex"}
# How much of the driver's log a diagnostic quotes.
_QUOTED_LINES = 4
_QUOTED_CHARS = 400
# Time allowed for each probe in a link worker.
_SECONDS_PER_PROBE = 20
DRIVER = "is rejected by the OpenGL driver"
UNLINKED = "does not link"


def missing_verdict(reason: str) -> bool:
    """Whether the driver left the probe without a link verdict."""
    return any(
        phrase in reason.partition("\n")[0]
        for phrase in (
            "the driver stopped while linking",
            "the driver compiles the translation only at a lower version",
            DRIVER,
            UNLINKED,
        )
    )


def stage(result: Result) -> str:
    """The stage ``result``'s probes link as, or an empty string when they do not link."""
    language = result.feature.language
    if language not in CONTEXTS or result.feature.target == "vulkan":
        return ""
    if language == "webgl":
        return _WEBGL_STAGES.get(result.feature.stage, "fragment")
    if result.feature.stage not in SHADER_TYPES:
        return ""
    # A GLSL compute probe runs in :mod:`.execution`, which compiles it on the same driver.
    if language == "glsl" and result.feature.stage == "compute":
        return ""
    return result.feature.stage


def links(feature, language: str) -> bool:
    """Whether a supported probe of ``feature`` in ``language`` links here, so the runner keeps its two sources."""
    probe = Result(feature, "output", "supported")
    return language == feature.language and bool(stage(probe))


def linkable(result: Result) -> bool:
    """Whether :func:`run` links ``result``: a supported row result of :data:`CONTEXTS` with both sources."""
    return (
        result.outcome == "supported"
        and not result.into
        and len(result.sources) == 2
        and bool(stage(result))
    )


def unlinkable(result: Result) -> str:
    """Why a supported graphics result of :data:`CONTEXTS` does not link here, or an empty string."""
    language = result.feature.language
    if result.outcome != "supported" or result.into or language not in CONTEXTS:
        return ""
    if result.feature.target == "vulkan":
        return "it is GLSL for Vulkan, which OpenGL does not compile"
    if result.feature.stage not in SHADER_TYPES and language != "webgl":
        return f"llvmpipe's OpenGL has no {result.feature.stage} stage"
    return ""


def prepared(language: str, link_stage: str, source: str) -> str:
    """``source`` as the driver compiles it: GLSL 4.60 lowered to 4.50 and a compute shader sized as its host would."""
    from . import execution, validators

    text = execution.runnable(language, source)
    return validators.host_sized_glsl(text) if link_stage == "compute" else text


def run(results: list[Result], workers: int = DEFAULT_WORKERS):
    """Link every :func:`linkable` result; return the results, the contexts used and the languages none linked in.

    A result whose translation the driver rejects or cannot link becomes wrong; one whose native probe does not link,
    or that cannot link here (:func:`unlinkable`), says why in ``unrun``.
    """
    from . import opengl_sampler_pairs

    results = list(results)
    jobs: dict[str, list[tuple[int, Result]]] = {}
    for index, result in enumerate(results):
        # The execution pass linked these shaders in the worker that ran them.
        if result.feature.language == "gles" and (result.linked or result.unrun):
            continue
        if result.linked and opengl_sampler_pairs.direct(result):
            continue
        if linkable(result):
            jobs.setdefault(CONTEXTS[result.feature.language][0], []).append(
                (index, result)
            )
        else:
            reason = unlinkable(result)
            if reason and not result.runtime and not result.unrun:
                results[index] = replace(result, unrun=reason)
    used, failed = {r.linked for r in results if r.linked}, set()
    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-linking-") as scratch:
        for api, items in sorted(jobs.items()):
            verdicts, context = _link_all(api, items, Path(scratch, api), workers)
            if not context:
                failed.update(r.feature.language for _, r in items)
                continue
            used.add(context)
            for index, result in items:
                results[index] = _judge(result, verdicts.get(index), context)
    return results, sorted(used), sorted(failed)


def _judge(result: Result, verdict: dict | None, context: str) -> Result:
    """``result`` with the verdict of linking its two probes in ``context``."""
    if verdict is None:
        return replace(
            result, unrun=f"on {context}, the driver stopped while linking it"
        )
    native, translated = verdict["native"], verdict["translated"]
    if native["status"] != "linked":
        return replace(result, unrun=f"on {context}, its native probe {_said(native)}")
    if translated["status"] == "linked":
        return replace(result, linked=context)
    if verdict.get("lowered"):
        return replace(
            result,
            unrun=f"on {context}, the driver compiles the translation only at a lower version than it declares, "
            f"and the translation {_said(translated)}",
        )
    detail = f"on {context}, the translation {_said(translated)}"
    return replace(result, outcome="wrong", detail=detail, linked=context)


def _said(record: dict) -> str:
    verb = DRIVER if record["status"] == "rejected" else UNLINKED
    lines = [
        line.rstrip() for line in record.get("log", "").splitlines() if line.strip()
    ]
    text = "\n".join(lines[:_QUOTED_LINES])
    if len(text) > _QUOTED_CHARS:
        text = text[: _QUOTED_CHARS - 1].rstrip() + "…"
    return f"{verb}\n{text}" if text else verb


def found(detail: str) -> bool:
    """Whether the diagnostic ``detail`` of a wrong result comes from linking its probe."""
    first = detail.partition("\n")[0]
    return first.startswith("on ") and any(
        f"the translation {text}" in first for text in (DRIVER, UNLINKED)
    )


def readbacks(
    items: list[tuple[int, Result]], root: Path, workers: int, *, api="opengles"
):
    """Run eligible shaders on the OpenGL or OpenGL ES context that linked them."""
    from . import gles_compute, opengl_sampler_pairs

    verdicts, context = _link_all(api, items, root, workers, readback=True)
    if not context:
        return
    for index, result in items:
        verdict = verdicts.get(index)
        linked = _judge(result, verdict, context)
        # Extension rows can already have a link verdict from driver validation.
        if linked.linked and linked.outcome == "supported" and not linked.unrun:
            readback = verdict.get("readback", {})
            if api == "opengl":
                readback = (
                    opengl_sampler_pairs.comparison(readback)
                    if context == opengl_sampler_pairs.RUNTIME
                    else {}
                )
            linked = gles_compute.judge(linked, readback)
        yield index, linked


def _link_all(
    api: str,
    items: list[tuple[int, Result]],
    root: Path,
    workers: int,
    *,
    readback=False,
):
    """Link ``items`` in ``api`` contexts, ``workers`` processes at a time; return ``({index: verdict}, context)``,
    with an empty context when none could be made."""
    from . import execution

    root.mkdir(parents=True)
    jobs = []
    for index, result in items:
        link_stage = stage(result)
        language = result.feature.language
        texts = [prepared(language, link_stage, text) for text in result.sources]
        jobs.append(
            {
                "id": index,
                "stage": link_stage,
                "sources": texts,
                "lowered": texts[1] != result.sources[1],
                **(
                    {
                        "inputs": execution.input_buffers(texts[0]),
                        **(
                            {"exchange": result.companion_sources}
                            if language == "gles" and result.companion_sources
                            else {}
                        ),
                        "feature": result.feature.name,
                        "output": result.direction == "output",
                    }
                    if readback
                    else {}
                ),
            }
        )
        if readback and api == "opengl":
            jobs[-1]["gradients"] = [
                prepared(language, link_stage, text) for text in result.sampler_colors
            ]
    chunks = [jobs[n::workers] for n in range(workers) if jobs[n::workers]]
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        done = list(
            pool.map(
                lambda pair: _link_chunk(api, pair[1], root / str(pair[0])),
                enumerate(chunks),
            )
        )
    verdicts, contexts = {}, set()
    for found_verdicts, context in done:
        verdicts.update(found_verdicts)
        contexts.add(context)
    contexts.discard("")
    return verdicts, min(contexts) if contexts else ""


def _link_chunk(api: str, jobs: list[dict], root: Path):
    """Link ``jobs`` in worker processes, starting another after one that stops; return the verdicts and context."""
    root.mkdir(parents=True)
    verdicts, context, remaining = {}, "", list(jobs)
    while remaining:
        request, answers = root / "jobs.json", root / "verdicts.jsonl"
        request.write_text(json.dumps({"api": api, "jobs": remaining}))
        answers.unlink(missing_ok=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.coverage.linking",
                    str(request),
                    str(answers),
                ],
                cwd=Path(__file__).resolve().parents[2],
                env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30 + _SECONDS_PER_PROBE * len(remaining),
                check=False,
            )
        except subprocess.TimeoutExpired:
            pass
        lines = answers.read_text().splitlines() if answers.exists() else []
        records = [json.loads(line) for line in lines if line.endswith("}")]
        if records and "context" in records[0]:
            context = records.pop(0)["context"]
        elif not context:
            # No context: every job of the chunk stays unlinked.
            return {}, ""
        for record in records:
            verdicts[record.pop("id")] = record
        done = {job["id"] for job in remaining if job["id"] in verdicts}
        # The job after the last answered one stopped the worker; the rest run again in a new one.
        rest = [job for job in remaining if job["id"] not in done]
        remaining = rest[1:]
    return verdicts, context


# The worker: it links in one context and answers one JSON line per job.

_EGL_PLATFORM_SURFACELESS_MESA = 0x31DD
_EGL_APIS = {"opengl": 0x30A2, "opengles": 0x30A0}
_EGL_CONTEXT_MAJOR_VERSION = 0x3098
_EGL_CONTEXT_MINOR_VERSION = 0x30FB
_EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 1
_EGL_NONE = 0x3038
_GL_COMPILE_STATUS = 0x8B81
_GL_LINK_STATUS = 0x8B82
_GL_PROGRAM_SEPARABLE = 0x8258
_GL_RENDERER = 0x1F01
_GL_VERSION = 0x1F02
_GL_EXTENSIONS = 0x1F03
_LOG_BYTES = 8192


class _Context:
    """An EGL context of ``api`` without a surface, made current, with the OpenGL entry points linking needs."""

    def __init__(self, api: str, major: int, minor: int):
        void = ctypes.c_void_p
        egl = ctypes.CDLL(ctypes.util.find_library("EGL") or "libEGL.so.1")
        egl.eglGetProcAddress.restype = void
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        egl.eglGetDisplay.restype = void
        egl.eglInitialize.argtypes = [void, void, void]
        egl.eglCreateContext.restype = void
        egl.eglCreateContext.argtypes = [void, void, void, void]
        egl.eglMakeCurrent.argtypes = [void, void, void, void]
        self._egl = egl
        display = None
        platform = egl.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
        if platform:
            get = ctypes.CFUNCTYPE(void, ctypes.c_uint, void, void)(platform)
            display = get(_EGL_PLATFORM_SURFACELESS_MESA, None, None)
        display = display or egl.eglGetDisplay(None)
        if not display or not egl.eglInitialize(display, None, None):
            raise RuntimeError("EGL has no display")
        if not egl.eglBindAPI(_EGL_APIS[api]):
            raise RuntimeError(f"EGL does not offer {api}")
        attributes = [
            _EGL_CONTEXT_MAJOR_VERSION,
            major,
            _EGL_CONTEXT_MINOR_VERSION,
            minor,
        ]
        if api == "opengl":
            attributes += [
                _EGL_CONTEXT_OPENGL_PROFILE_MASK,
                _EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            ]
        attributes.append(_EGL_NONE)
        listed = (ctypes.c_int * len(attributes))(*attributes)
        context = egl.eglCreateContext(display, None, None, listed)
        if not context or not egl.eglMakeCurrent(display, None, None, context):
            raise RuntimeError(
                f"EGL cannot make an {api} {major}.{minor} context current"
            )
        uint, sint, text = ctypes.c_uint, ctypes.c_int, ctypes.c_char_p
        self.glGetString = self._gl("glGetString", text, uint)
        self.glCreateShader = self._gl("glCreateShader", uint, uint)
        self.glShaderSource = self._gl(
            "glShaderSource", None, uint, sint, ctypes.POINTER(text), void
        )
        self.glCompileShader = self._gl("glCompileShader", None, uint)
        self.glGetShaderiv = self._gl(
            "glGetShaderiv", None, uint, uint, ctypes.POINTER(sint)
        )
        self.glGetShaderInfoLog = self._gl(
            "glGetShaderInfoLog", None, uint, sint, void, text
        )
        self.glDeleteShader = self._gl("glDeleteShader", None, uint)
        self.glCreateProgram = self._gl("glCreateProgram", uint)
        self.glAttachShader = self._gl("glAttachShader", None, uint, uint)
        self.glProgramParameteri = self._gl(
            "glProgramParameteri", None, uint, uint, sint
        )
        self.glLinkProgram = self._gl("glLinkProgram", None, uint)
        self.glGetProgramiv = self._gl(
            "glGetProgramiv", None, uint, uint, ctypes.POINTER(sint)
        )
        self.glGetProgramInfoLog = self._gl(
            "glGetProgramInfoLog", None, uint, sint, void, text
        )
        self.glDeleteProgram = self._gl("glDeleteProgram", None, uint)

    def _gl(self, name: str, result, *arguments):
        address = self._egl.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"the OpenGL driver has no {name}")
        return ctypes.CFUNCTYPE(result, *arguments)(address)

    def identity(self, api: str) -> str:
        renderer = (self.glGetString(_GL_RENDERER) or b"").decode()
        name = (
            "llvmpipe"
            if renderer.startswith("llvmpipe")
            else renderer.split(" ")[0].lower()
        )
        return f"{api}-{name or 'unknown'}"

    def link(self, shader_type: int, source: str) -> dict:
        """Compile ``source`` as a shader of ``shader_type`` and link it alone in a separable program."""
        status, log = ctypes.c_int(), ctypes.create_string_buffer(_LOG_BYTES)
        shader = self.glCreateShader(shader_type)
        encoded = ctypes.c_char_p(source.encode())
        self.glShaderSource(shader, 1, ctypes.byref(encoded), None)
        self.glCompileShader(shader)
        self.glGetShaderiv(shader, _GL_COMPILE_STATUS, ctypes.byref(status))
        if not status.value:
            self.glGetShaderInfoLog(shader, _LOG_BYTES, None, log)
            self.glDeleteShader(shader)
            return {"status": "rejected", "log": log.value.decode(errors="replace")}
        program = self.glCreateProgram()
        self.glProgramParameteri(program, _GL_PROGRAM_SEPARABLE, 1)
        self.glAttachShader(program, shader)
        self.glLinkProgram(program)
        self.glGetProgramiv(program, _GL_LINK_STATUS, ctypes.byref(status))
        self.glGetProgramInfoLog(program, _LOG_BYTES, None, log)
        self.glDeleteProgram(program)
        self.glDeleteShader(shader)
        if not status.value:
            return {"status": "unlinked", "log": log.value.decode(errors="replace")}
        return {"status": "linked"}


def _api_version(api: str) -> tuple[int, int]:
    return next(
        (major, minor) for name, major, minor in CONTEXTS.values() if name == api
    )


def _serve(request: Path, answers: Path) -> int:
    data = json.loads(request.read_text())
    api = data["api"]
    try:
        context = _Context(api, *_api_version(api))
    except (OSError, RuntimeError):
        return 1
    identity = context.identity(api)
    with answers.open("w") as out:
        out.write(json.dumps({"context": identity}) + "\n")
        out.flush()
        for job in data["jobs"]:
            if "gl_pair" in job:
                from . import opengl_pairs

                reply = opengl_pairs.capture(context, job, api)
                out.write(json.dumps({"id": job["id"], **reply}) + "\n")
                out.flush()
                continue
            extension = job.get("extension")
            if "es_vulkan" in job:
                from . import gles_vulkan_pairs

                reply = gles_vulkan_pairs.capture(context, api, job)
                out.write(json.dumps({"id": job["id"], **reply}) + "\n")
                out.flush()
                continue
            if "opencl_pair" in job:
                from . import gles_from_opencl

                reply = gles_from_opencl.dispatch(context, identity, job)
                out.write(json.dumps({"id": job["id"], **reply}) + "\n")
                out.flush()
                continue
            if "webgl_pair" in job:
                from . import webgl_pair_draw

                reply = webgl_pair_draw.draw(context, api, identity, job)
                out.write(json.dumps({"id": job["id"], **reply}) + "\n")
                out.flush()
                continue
            if "glsl_pocl" in job:
                from . import glsl_opencl_desktop

                reply = glsl_opencl_desktop.capture(context, identity, job)
                out.write(json.dumps({"id": job["id"], **reply}) + "\n")
                out.flush()
                continue
            if extension:
                available = context.glGetString(_GL_EXTENSIONS) or b""
                if api != "opengles" or extension.encode() not in available.split():
                    out.write(json.dumps({"id": job["id"]}) + "\n")
                    out.flush()
                    continue
            from . import gles_compute, opengl_sampler_pairs

            kind = SHADER_TYPES[job["stage"]]
            native, translated = (context.link(kind, text) for text in job["sources"])
            verdict = {"id": job["id"], "native": native, "translated": translated}
            if (
                "gradients" in job
                and api == "opengl"
                and identity == opengl_sampler_pairs.RUNTIME
                and native["status"] == translated["status"] == "linked"
            ):
                verdict["readback"] = opengl_sampler_pairs.draw(context, job)
            if (
                "inputs" in job
                and identity == gles_compute.RUNTIME
                and native["status"] == translated["status"] == "linked"
            ):
                if job["stage"] == "fragment":
                    from . import gles_fragments

                    verdict["readback"] = gles_fragments.compare(
                        job["sources"], job["feature"], context, output=job["output"]
                    )
                elif job["stage"] in (
                    "vertex",
                    "geometry",
                    "tessellation-control",
                    "tessellation-evaluation",
                ):
                    from . import gles_feedback

                    verdict["readback"] = gles_feedback.compare(
                        job["sources"], job["feature"], context
                    )
                elif "exchange" in job:
                    from . import gles_fences

                    verdict["readback"] = gles_fences.compare(
                        job["sources"],
                        job["inputs"],
                        job["feature"],
                        job["exchange"],
                        output=job["output"],
                        driver=context,
                    )
                else:
                    verdict["readback"] = gles_compute.compare(
                        job["sources"],
                        job["inputs"],
                        job["feature"],
                        output=job["output"],
                        driver=context,
                    )
            if job.get("lowered"):
                verdict["lowered"] = True
            if extension:
                verdict["extension"] = extension
                verdict["version"] = context.glGetString(_GL_VERSION).decode(
                    errors="replace"
                )
            out.write(json.dumps(verdict) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(_serve(Path(sys.argv[1]), Path(sys.argv[2])))
