"""The multiview view index ``gl_ViewIndex`` in OpenGL and WebGL output.

CrossGL reads the view index as ``gl_ViewIndex`` (HLSL ``SV_ViewID``, Metal ``amplification_id``), an ``int``.
GLSL has two spellings of it:

- GL_EXT_multiview declares ``highp int gl_ViewIndex`` in the vertex, tessellation, geometry and fragment languages
  and "can be applied to OpenGL GLSL versions 1.40 (#version 140) and higher". Vulkan GLSL and OpenGL SPIR-V
  (``GL_SPIRV``) use it; no OpenGL driver compiles it from source.
- GL_OVR_multiview2 declares ``uint gl_ViewID_OVR`` in the vertex and fragment languages of OpenGL and of OpenGL ES
  3.00, which is also a WebGL 2 extension. The view count, ``layout(num_views = N) in;``, is a vertex shader
  qualifier; "the behavior is as if it had been set to 1" in a vertex shader that does not declare it.

So a program whose view index is read only by fragment stages reads it through ``CROSSGL_VIEW_INDEX``, which the
prelude defines as ``gl_ViewIndex`` under GL_EXT_multiview for Vulkan and OpenGL SPIR-V and as
``int(gl_ViewID_OVR)`` under GL_OVR_multiview2 otherwise; WebGL output reads ``int(gl_ViewID_OVR)`` directly. A program whose geometry,
tessellation or mesh stages read it keeps ``gl_ViewIndex`` under GL_EXT_multiview, the only extension that declares
it there.

A vertex stage states the GL_OVR_multiview view count with the stage layout qualifier ``num_views``, which a GLSL ES
or WebGL 2 source passes on. Output writes it as ``layout(num_views = N) in;`` under GL_OVR_multiview2, whether or not
the stage reads the view index, because a draw into an N-view framebuffer with a vertex shader of another view count
is an error (GL_OVR_multiview, "Errors"). Vulkan and OpenGL SPIR-V take the view count from the render pass, so the
line is left out there. A vertex stage that reads the view index then reads it as the fragment stages do.

HLSL, Metal, SPIR-V and Vulkan GLSL state no view count: it belongs to the render pass. A vertex stage of theirs that
reads the view index takes its count from the macro ``CROSSGL_NUM_VIEWS``, which output defines as 2, the count of
stereo rendering, unless the host defines it. A draw into a framebuffer of another count is an error rather than a wrong
picture (GL_OVR_multiview, "Errors"), so a host that renders another number of views must define the macro.

The view index is refused in any stage GLSL does not declare it for. A line outside every stage guard of a multi-stage program counts as read by each of the program's stages.

An ``#extension`` line of the source for either multiview extension is replaced by the lines output writes.
"""

from __future__ import annotations

import re

from .stage_utils import normalize_stage_name

__all__ = [
    "NUM_VIEWS_MACRO",
    "VIEW_INDEX_MACRO",
    "lower_view_index",
    "vertex_view_count_layout",
]

VIEW_INDEX = "gl_ViewIndex"
VIEW_INDEX_MACRO = "CROSSGL_VIEW_INDEX"
_OVR_VIEW_INDEX = "int(gl_ViewID_OVR)"
_EXT_MULTIVIEW = "#extension GL_EXT_multiview : require"
_OVR_MULTIVIEW = "#extension GL_OVR_multiview2 : require"

_FRAGMENT_PRELUDE = (
    "#if defined(GL_SPIRV) || defined(VULKAN)",
    _EXT_MULTIVIEW,
    f"#define {VIEW_INDEX_MACRO} {VIEW_INDEX}",
    "#else",
    _OVR_MULTIVIEW,
    f"#define {VIEW_INDEX_MACRO} {_OVR_VIEW_INDEX}",
    "#endif",
)
_NOT_SPIRV = "#if !defined(GL_SPIRV) && !defined(VULKAN)"
_VIEW_COUNT = "num_views"

# The stages other than vertex whose GLSL language declares gl_ViewIndex (GL_EXT_multiview; GL_EXT_mesh_shader for
# mesh shaders, which glslang declares it in, unlike task shaders).
_EXT_STAGES = frozenset(
    {"fragment", "geometry", "tessellation_control", "tessellation_evaluation", "mesh"}
)
NUM_VIEWS_MACRO = "CROSSGL_NUM_VIEWS"
_HOST_VIEW_COUNT = (
    f"// {NUM_VIEWS_MACRO}: the views of the framebuffer drawn into; define it to render another number of views.",
    f"#ifndef {NUM_VIEWS_MACRO}",
    f"#define {NUM_VIEWS_MACRO} 2",
    "#endif",
    f"layout({_VIEW_COUNT} = {NUM_VIEWS_MACRO}) in;",
)

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_VIEW_INDEX_WORD = re.compile(rf"\b{VIEW_INDEX}\b")
_VIEW_COUNT_LAYOUT = re.compile(rf"\blayout\s*\(\s*{_VIEW_COUNT}\b")
# A source #extension line for GL_EXT_multiview, GL_OVR_multiview or GL_OVR_multiview2.
_MULTIVIEW_EXTENSION_LINE = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+GL_(?:EXT_multiview|OVR_multiview2?)[ \t]*:[^\n]*\n?",
    re.M,
)
_DIRECTIVE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b\s*(\w*)")


def _reading_stages(code, guards, program_stages):
    """The stages that read the view index in rendered ``code``, from the stage guards around each read."""
    guard_stages = {}
    for stage, macro in guards.items():
        # One macro guards task, amplification and object stages; the first names them.
        if macro:
            guard_stages.setdefault(macro, stage)
    stack = []
    stages = set()
    for line in _COMMENT.sub(" ", code).splitlines():
        directive = _DIRECTIVE.match(line)
        if directive:
            keyword, name = directive.groups()
            if keyword in {"if", "ifdef", "ifndef"}:
                stack.append(guard_stages.get(name) if keyword == "ifdef" else None)
            elif keyword in {"elif", "else"} and stack:
                stack[-1] = None
            elif keyword == "endif" and stack:
                stack.pop()
            continue
        if not _VIEW_INDEX_WORD.search(line):
            continue
        guarded = [stage for stage in stack if stage is not None]
        stages |= {guarded[-1]} if guarded else set(program_stages)
    return stages


def _with_prelude(code, lines):
    """``code`` with ``lines`` after its ``#version`` line (or first, when it has none)."""
    head, newline, rest = code.partition("\n")
    prelude = "\n".join(lines)
    if head.lstrip().startswith("#version"):
        return f"{head}\n{prelude}\n{rest}" if newline else f"{head}\n{prelude}\n"
    return f"{prelude}\n{code}"


def _view_count(codegen, stage_layout_qualifiers):
    """The view count ``N`` of a vertex stage's ``layout(num_views = N) in``, or None when it states none.

    GL_OVR_multiview takes an integral constant expression greater than zero; a count of any other form is refused.
    """
    counts = []
    for entry in codegen.glsl_stage_layout_entries(stage_layout_qualifiers, "in"):
        if str(getattr(entry, "name", "")).lower() != _VIEW_COUNT:
            continue
        arguments = getattr(entry, "arguments", None) or []
        value = (
            getattr(arguments[0], "value", arguments[0])
            if len(arguments) == 1
            else None
        )
        text = str(value).strip()
        if isinstance(value, bool) or not text.isdigit() or int(text) <= 0:
            codegen.refuse_lowering(
                f"'layout({_VIEW_COUNT})': the GL_OVR_multiview view count must be one integer constant "
                f"greater than zero, not {value!r}"
            )
            return None
        counts.append(int(text))
    if len(set(counts)) > 1:
        codegen.refuse_lowering(
            f"'layout({_VIEW_COUNT})': a vertex shader states the view counts {sorted(set(counts))}; "
            "GL_OVR_multiview takes one"
        )
        return None
    return counts[0] if counts else None


def vertex_view_count_layout(codegen, stage_layout_qualifiers=None):
    """The ``layout(num_views = N) in;`` line of a vertex stage that states its multiview view count, or ``""``."""
    count = _view_count(codegen, stage_layout_qualifiers)
    if count is None:
        return ""
    line = f"layout({_VIEW_COUNT} = {count}) in;\n"
    if codegen.GLSL_TARGET_DISPLAY_NAME == "WebGL":
        return line
    return f"{_NOT_SPIRV}\n{line}#endif\n"


def _refuse_unread_stages(codegen, stages, allowed):
    """Refuse each stage of ``stages`` outside ``allowed``; True when one was refused."""
    refused = False
    for stage in sorted(stages - allowed):
        refused = True
        codegen.refuse_lowering(
            f"'{VIEW_INDEX}': GLSL declares the multiview view index in no {stage} shader"
        )
    return refused


def _with_host_view_count(code, webgl, guard):
    """``code`` with the vertex stage's host-defined view count after its leading directives.

    ``#extension`` lines must precede every other token, so the layout goes before the first line that is not a
    directive or a comment, outside the conditional groups open there. ``guard`` is the vertex stage's macro in a
    program of several stages.
    """
    lines = code.split("\n")
    depth = place = 0
    for number, line in enumerate(_COMMENT.sub(_blank_lines, code).split("\n")):
        text = line.strip()
        directive = _DIRECTIVE.match(line)
        if text and not text.startswith("#"):
            break
        if directive:
            keyword = directive.group(1)
            depth += keyword.startswith("if") - (keyword == "endif")
        if text and not depth:
            place = number + 1
    conditions = [] if webgl else ["!defined(GL_SPIRV) && !defined(VULKAN)"]
    if guard:
        conditions.append(f"defined({guard})")
    block = list(_HOST_VIEW_COUNT)
    if conditions:
        block = [f"#if {' && '.join(conditions)}", *block, "#endif"]
    return "\n".join(lines[:place] + block + lines[place:])


def _blank_lines(comment):
    return "\n" * comment.group().count("\n")


def lower_view_index(codegen, ast, target_stage, code):
    """Spell the view index of rendered ``code`` for the target profile, or refuse the stages that cannot read it.

    Code with a vertex stage's view count also gets the GL_OVR_multiview2 extension the count needs.
    """
    if not isinstance(code, str):
        return code
    source = _COMMENT.sub(" ", code)
    reads = bool(_VIEW_INDEX_WORD.search(source))
    counted = bool(_VIEW_COUNT_LAYOUT.search(source))
    if not reads and not counted:
        return code
    webgl = codegen.GLSL_TARGET_DISPLAY_NAME == "WebGL"
    stages = set()
    if reads:
        program_stages = {
            normalize_stage_name(stage)
            for stage in codegen.glsl_stage_names(ast, target_stage)
        }
        guards = {
            stage: codegen.glsl_stage_guard_macro(stage)
            for stage in codegen.GLSL_STAGE_GUARD_MACROS
        }
        stages = _reading_stages(code, guards, program_stages)
        allowed = {"vertex", "fragment"} if webgl else _EXT_STAGES | {"vertex"}
        if _refuse_unread_stages(codegen, stages, allowed):
            return code
    code = _MULTIVIEW_EXTENSION_LINE.sub("", code)
    if webgl or stages <= {"vertex", "fragment"}:
        if webgl:
            code = _VIEW_INDEX_WORD.sub(_OVR_VIEW_INDEX, code)
            prelude = (_OVR_MULTIVIEW,)
        elif reads:
            code = _VIEW_INDEX_WORD.sub(VIEW_INDEX_MACRO, code)
            prelude = _FRAGMENT_PRELUDE
        else:
            prelude = (_NOT_SPIRV, _OVR_MULTIVIEW, "#endif")
        code = _with_prelude(code, prelude)
        if "vertex" in stages and not counted:
            guard = guards.get("vertex") if len(program_stages) > 1 else None
            code = _with_host_view_count(code, webgl, guard)
        return code
    if counted:
        return _with_prelude(
            code, (_EXT_MULTIVIEW, _NOT_SPIRV, _OVR_MULTIVIEW, "#endif")
        )
    return _with_prelude(code, (_EXT_MULTIVIEW,))
