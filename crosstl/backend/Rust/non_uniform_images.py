"""Non-uniform sampled image and sampler indices in rust-gpu modules.

spirv-std decorates the operands of its sampling operations with NonUniform. rust-gpu's
linker strips those decorations unless the module declares ShaderNonUniform. Capability
declarations are module-wide, even when written inside a single index expression.
"""

from __future__ import annotations

import re

from .glam_affine import program_words
from .image_aliases import add_image_aliases
from .RustAst import BlockNode, FunctionCallNode, UnsafeBlockNode
from .value_types import walk_nodes

__all__ = ["prepare_image_resources", "is_sampled_array"]

_CAPABILITIES = frozenset(
    {
        '"OpCapability ShaderNonUniform"',
        '"OpCapability SampledImageArrayNonUniformIndexing"',
    }
)
_EXTENSION = 'r#"OpExtension "SPV_EXT_descriptor_indexing""#'
_SAMPLED_ARRAY = re.compile(
    r"(?:[iu]?(?:texture|sampler)(?:[123]D|Cube)(?:Array)?(?:Shadow)?|sampler(?:Shadow|Comparison)?)\[\d*\]"
)


def is_sampled_array(type_name):
    return _SAMPLED_ARRAY.fullmatch(type_name) is not None


def _declares_non_uniform_sampling(node, macros):
    """Accept only the two capabilities, optionally with the descriptor indexing extension.

    The parser keeps asm!'s token tree opaque. Each accepted string is a complete
    declaration with no operands, escapes, placeholders or executable instructions.
    """
    if not isinstance(node, UnsafeBlockNode) or len(node.block.statements) != 1:
        return False
    call = node.block.statements[0]
    if (
        not isinstance(call, FunctionCallNode)
        or not isinstance(call.name, str)
        or call.name not in macros
    ):
        return False
    if len(call.args) != 1 or not isinstance(call.args[0], str):
        return False
    strings = tuple(
        part.strip() for part in call.args[0].strip().removesuffix(",").split(",")
    )
    declarations = set(strings)
    return len(strings) == len(declarations) and declarations in (
        _CAPABILITIES,
        _CAPABILITIES | {_EXTENSION},
    )


def prepare_image_resources(program, parse):
    """Expand image type aliases and recognize the descriptor indexing declarations."""
    words = program_words(program)
    add_image_aliases(program, words, parse)
    if not {"ShaderNonUniform", "SampledImageArrayNonUniformIndexing"} <= words:
        # The same module may be rendered again after the declarations have been consumed.
        return getattr(program, "non_uniform_samples", False)
    if any(use.alias == "core" for use in program.use_statements):
        return False

    macros = {"core::arch::asm!"}
    if any(
        use.path == "core::arch::asm" and not use.alias
        for use in program.use_statements
    ):
        macros.add("asm!")
    declared = False
    for node, _ in walk_nodes(program):
        if isinstance(node, BlockNode):
            # An unsafe block containing only the declarations has no value. Removing
            # it here also leaves a surrounding index block as just its tail expression.
            kept = [
                statement
                for statement in node.statements
                if not _declares_non_uniform_sampling(statement, macros)
                or statement.block.returns_value is not None
            ]
            if len(kept) != len(node.statements):
                node.statements[:] = kept
                declared = True
        elif _declares_non_uniform_sampling(node, macros):
            node.block.statements.clear()
            declared = True
    program.non_uniform_samples = declared
    return declared
