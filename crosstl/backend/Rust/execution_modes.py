"""The execution modes a rust-gpu entry attribute names, as CrossGL stage layout qualifiers.

``#[spirv(fragment(early_fragment_tests))]`` asks for the depth and stencil tests before the fragment shader runs
(SPIR-V ``ExecutionMode EarlyFragmentTests``); CrossGL writes it as GLSL does, ``layout(early_fragment_tests) in;``
in the fragment stage. ``depth_replacing`` is implied by a write of the fragment depth and needs no qualifier, as ``stencil_ref_replacing_ext`` is by a write of the stencil reference.
``depth_greater``, ``depth_less`` and ``depth_unchanged`` become the attribute of that name on the depth output.
Any other mode inside the stage's parentheses has no CrossGL spelling here and is refused by name, because
dropping it would change what the stage does.
"""

from __future__ import annotations

from .import_tables import RUST_SPIRV_STAGES
from .primitive_stages import PRIMITIVE_STAGES

# The modes that promise how the written depth relates to the fragment's, which CrossGL writes on the depth output.
_DEPTH_MODES = ("depth_greater", "depth_less", "depth_unchanged")
# CrossGL stage-scope layout lines of each execution mode, per stage.
_STAGE_MODES = {
    "fragment": {
        "early_fragment_tests": "layout(early_fragment_tests) in;",
        "post_depth_coverage": "layout(post_depth_coverage) in;",
        "depth_replacing": None,
        "stencil_ref_replacing_ext": None,
        **dict.fromkeys(_DEPTH_MODES),
    },
}


def _stage_modes(tokens):
    """``(name, value)`` of each entry before the ``)`` that closes the stage's parentheses; a bare mode has no value.

    The attribute parser keeps no commas, so ``entry_point_name = "fs", origin_upper_left`` arrives as
    ``entry_point_name``, ``=``, ``"fs"``, ``origin_upper_left``.
    """
    modes, depth, index = [], 0, 0
    while index < len(tokens):
        token = tokens[index]
        if token == ")" and depth == 0:
            break
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and index + 2 < len(tokens) and tokens[index + 1] == "=":
            modes.append((token, tokens[index + 2]))
            index += 3
            continue
        elif depth == 0 and token not in {",", "="}:
            modes.append((token, None))
        index += 1
    return modes


class RustExecutionModeMixin:
    """Read the execution modes of an entry's ``#[spirv(stage(...))]`` attribute."""

    #: The modes of the entry point whose parameters are being read.
    current_stage_modes: tuple | list = ()

    def stage_execution_modes(self, attributes, shader_type):
        """The bare execution-mode names inside ``#[spirv(<shader_type>(...))]``, in source order."""
        return [
            name
            for name, value in self.stage_execution_mode_values(attributes, shader_type)
            if value is None
        ]

    def stage_execution_mode_values(self, attributes, shader_type):
        """``(name, value)`` of the execution modes, without the entry's name (``entry_point_name = "..."``)."""
        modes = []
        for attr in self.effective_attributes(attributes or []):
            if getattr(attr, "name", None) != "spirv":
                continue
            args = [str(token) for token in attr.args or []]
            for index, token in enumerate(args[:-1]):
                if (
                    RUST_SPIRV_STAGES.get(token) != shader_type
                    or args[index + 1] != "("
                ):
                    continue
                modes.extend(
                    mode
                    for mode in _stage_modes(args[index + 2 :])
                    if mode[0] != "entry_point_name"
                )
        return modes

    def stage_parameter_semantic(self, semantic, qualifier):
        """The semantic of an entry parameter where it depends on the direction or on the entry's modes."""
        if qualifier != "out":
            return semantic.replace("@ gl_SampleMask", "@ gl_SampleMaskIn")
        if "@ gl_FragDepth" in semantic:
            for mode in _DEPTH_MODES:
                if mode in self.current_stage_modes:
                    semantic += f" @ {mode}"
        return semantic

    def stage_execution_mode_lines(self, func, shader_type):
        """The CrossGL layout lines of ``func``'s execution modes; refuse a mode with no CrossGL spelling."""
        if shader_type == "compute":
            # ``compute(threads(...))`` is the workgroup size, written as ``@numthreads``.
            return []
        if shader_type in PRIMITIVE_STAGES:
            return self.primitive_stage_layouts(func, shader_type)
        known = _STAGE_MODES.get(shader_type, {})
        lines = []
        for mode in self.stage_execution_modes(func.attributes, shader_type):
            if mode not in known:
                self.refuse_import(
                    f"#[spirv({shader_type}({mode}))] on '{func.name}': the execution mode has no CrossGL "
                    "spelling in the Rust importer"
                )
                continue
            line = known[mode]
            if line is not None and line not in lines:
                lines.append(line)
        return lines
