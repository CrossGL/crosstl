"""The execution modes a rust-gpu entry attribute names, as CrossGL stage layout qualifiers.

``#[spirv(fragment(early_fragment_tests))]`` asks for the depth and stencil tests before the fragment shader runs
(SPIR-V ``ExecutionMode EarlyFragmentTests``); CrossGL writes it as GLSL does, ``layout(early_fragment_tests) in;``
in the fragment stage. ``depth_replacing`` is implied by a write of the fragment depth and needs no qualifier, as ``stencil_ref_replacing_ext`` is by a write of the stencil reference.
``depth_greater``, ``depth_less`` and ``depth_unchanged`` become the attribute of that name on the depth output.
Any other mode inside the stage's parentheses has no CrossGL spelling here and is refused by name, because
dropping it would change what the stage does.
"""

from __future__ import annotations

# The modes that promise how the written depth relates to the fragment's, which CrossGL writes on the depth output.
_DEPTH_MODES = ("depth_greater", "depth_less", "depth_unchanged")
# CrossGL stage-scope layout lines of each execution mode, per stage.
_STAGE_MODES = {
    "fragment": {
        "early_fragment_tests": "layout(early_fragment_tests) in;",
        "depth_replacing": None,
        "stencil_ref_replacing_ext": None,
        **dict.fromkeys(_DEPTH_MODES),
    },
}


def _stage_mode_names(tokens):
    """The bare names before the ``)`` that closes the stage's parentheses, skipping ``key = value`` options.

    The attribute parser keeps no commas, so ``entry_point_name = "fs", origin_upper_left`` arrives as
    ``entry_point_name``, ``=``, ``"fs"``, ``origin_upper_left``.
    """
    names, depth, index = [], 0, 0
    while index < len(tokens):
        token = tokens[index]
        if token == ")" and depth == 0:
            break
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and index + 1 < len(tokens) and tokens[index + 1] == "=":
            index += 3
            continue
        elif depth == 0 and token not in {",", "="}:
            names.append(token)
        index += 1
    return names


class RustExecutionModeMixin:
    """Read the execution modes of an entry's ``#[spirv(stage(...))]`` attribute."""

    #: The modes of the entry point whose parameters are being read.
    current_stage_modes: tuple | list = ()

    def stage_execution_modes(self, attributes, shader_type):
        """The execution-mode names inside ``#[spirv(<shader_type>(...))]``, in source order.

        ``key = value`` entries (``entry_point_name = "..."``) are options of the entry, not modes.
        """
        modes = []
        for attr in self.effective_attributes(attributes or []):
            if getattr(attr, "name", None) != "spirv":
                continue
            args = [str(token) for token in attr.args or []]
            for index, token in enumerate(args[:-1]):
                if token != shader_type or args[index + 1] != "(":
                    continue
                modes.extend(_stage_mode_names(args[index + 2 :]))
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
