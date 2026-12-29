"""``layout(post_depth_coverage) in;``: the coverage mask after the depth and stencil tests.

A fragment shader's input mask normally holds the samples that the primitive covers. With this request it holds the
samples that are left after the depth and stencil tests, which then run before the shader. Metal writes it in the
attribute ``[[sample_mask, post_depth_coverage]]`` (Metal Shading Language 3.2, section 5.2.3.4), GLSL as a layout
(GL_ARB_post_depth_coverage, GL_EXT_post_depth_coverage) and SPIR-V as the execution mode ``PostDepthCoverage``
(SPV_KHR_post_depth_coverage). CrossGL has GLSL's layout.

The mode asks for early tests too: GL_ARB_post_depth_coverage implies them, Metal and Vulkan require the request
beside it. :func:`settle_post_depth_coverage` writes both, so that every generator finds early tests where it looks
for them. Direct3D's ``SV_Coverage`` and WGSL's ``sample_mask`` are the samples that the primitive covers (Direct3D
11.3 functional specification, section 16.3.2), whatever the tests do, and the other targets have no such request
either. A program that reads the mask is refused there; one that does not only needs the early tests.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX
from ..refusals import TargetRefusal
from .declared_types import _nodes
from .scoped_walk import program_stages

__all__ = [
    "POST_DEPTH_COVERAGE",
    "PostDepthCoverageUnsupportedError",
    "settle_post_depth_coverage",
]

POST_DEPTH_COVERAGE = "post_depth_coverage"
_EARLY_TESTS = "early_fragment_tests"
# CrossGL keeps the layout as it stands; the others have no fragment stage, which their generators say.
_LEFT_ALONE = frozenset({"", "cgl", "crossgl", "cuda", "hip", "opencl"})
_WITH_REQUEST = frozenset(
    {"glsl", "opengl", "metal", "rust", "slang", "spirv", "vulkan"}
)
_MASKS = frozenset({"gl_samplemaskin", "sample_mask", "sv_coverage"})


class PostDepthCoverageUnsupportedError(TargetRefusal):
    """A program that reads the coverage after the depth test, for a target that only has the one before it."""

    code = f"{CODE_PREFIX}post-depth-coverage-unsupported"
    missing_capabilities = ("fragment.post-depth-coverage",)


def settle_post_depth_coverage(program, target) -> None:
    """Ask for early tests beside ``post_depth_coverage``, and refuse or drop the request where it has no form."""
    if target in _LEFT_ALONE:
        return
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if not _take_request(stage, entry):
            continue
        requests = [_EARLY_TESTS]
        if target in _WITH_REQUEST:
            requests.append(POST_DEPTH_COVERAGE)
        elif _reads_mask(program):
            raise PostDepthCoverageUnsupportedError(
                f"{target} has no coverage mask from after the depth and stencil tests (post_depth_coverage), "
                "only the samples that the primitive covers",
                span=getattr(entry, "source_location", None),
            )
        stage.layout_qualifiers = [
            *(getattr(stage, "layout_qualifiers", None) or []),
            *(
                A.LayoutQualifierNode([A.AttributeNode(request)], "in")
                for request in requests
            ),
        ]


def _take_request(stage, entry):
    """Whether ``stage`` asks for the mask after the tests, in a layout or an attribute, which are then removed."""
    found = False
    layouts = []
    for layout in getattr(stage, "layout_qualifiers", None) or []:
        if isinstance(layout, A.LayoutQualifierNode):
            kept = _without_request(layout.entries)
            if len(kept) != len(layout.entries):
                found, layout.entries = True, kept
                if not kept:
                    continue
        layouts.append(layout)
    if found:
        stage.layout_qualifiers = layouts
    for node in (entry, *(getattr(entry, "parameters", None) or [])):
        attributes = getattr(node, "attributes", None) or []
        kept = _without_request(attributes)
        if len(kept) != len(attributes):
            found, node.attributes = True, kept
    return found


def _without_request(attributes):
    return [
        attribute
        for attribute in attributes
        if str(getattr(attribute, "name", "")).lower() != POST_DEPTH_COVERAGE
    ]


def _reads_mask(program):
    """Whether ``program`` reads the mask, under the built-in's name or as an input that has its semantic."""
    inputs, reads = {"gl_SampleMaskIn"}, set()
    for node in _nodes(program):
        if isinstance(node, A.IdentifierNode):
            reads.add(node.name)
        elif isinstance(node, A.MemberAccessNode):
            reads.add(node.member)
        elif isinstance(node, (A.VariableNode, A.ParameterNode, A.StructMemberNode)):
            names = [getattr(node, "semantic", None)]
            names += [entry.name for entry in getattr(node, "attributes", None) or []]
            if any(str(name).lower() in _MASKS for name in names if name):
                inputs.add(node.name)
    return bool(inputs & reads)
