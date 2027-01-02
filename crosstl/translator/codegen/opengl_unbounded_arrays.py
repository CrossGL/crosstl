"""Lengths of unsized resource arrays in GLSL output whose index has no bound.

A Vulkan or Direct3D program indexes ``uniform sampler2D tex[];`` with any value: the host decides how many
descriptors it binds. OpenGL GLSL requires a length to index such an array with a run-time value.
:mod:`.resource_array_bounds` proves one for many indices (``tex[i & 3]``). For an index it cannot bound, the array now
takes every texture unit that its stage has left, which is as many textures as an OpenGL host can bind to it:

.. code-block:: glsl

    layout(binding = 0) uniform sampler2D base;
    #ifdef VULKAN
    layout(binding = 1) uniform sampler2D tex[];
    #else
    layout(binding = 1) uniform sampler2D tex[gl_MaxTextureImageUnits - 1];
    #endif

The array holds the units from its binding on, so no other texture may have a higher binding, and a program has one
such array of textures and one of images. Where GLSL output writes no bindings, the host places the array. OpenGL
limits a stage's own units and the units of all stages together (GLSL 4.60 section 7.3), and the length keeps to both.

GLSL has no constant for the number of storage buffers, so the host gives the length of an array of buffers with a
macro, as Metal's PyTorch kernels need it for ``constant IndexAB* indices``, a list of pointers:

.. code-block:: glsl

    #ifndef CROSSGL_BUFFERS_INDICES
    #ifdef VULKAN
    #define CROSSGL_BUFFERS_INDICES
    #else
    #error "the host binds this array of buffers: define CROSSGL_BUFFERS_INDICES with its length after #version"
    #endif
    #endif
    layout(std430, binding = 5) readonly buffer indicesBuffer { int data[]; } indices[CROSSGL_BUFFERS_INDICES];

Buffer references, ray queries, ray tracing and EXT mesh shaders require Vulkan. Its runtime descriptor
arrays, structured buffers included, stay unsized. Each array occupies a single binding.
"""

from __future__ import annotations

import re

from ..ast import ArrayAccessNode, IdentifierNode, MemberAccessNode
from ..stage_utils import normalize_stage_name
from .glsl_version_choices import compared_version
from .glsl_vulkan_extensions import vulkan_only_extension
from .glsl_vulkan_resources import NONUNIFORM_EXTENSION
from .resource_array_bounds import (
    DynamicIndexSizes,
    ResourceArrayIndexUnboundedError,
)
from .resource_arrays import collect_resource_array_size_hints

__all__ = ["OpenGLResourceArraySizeMixin", "UnboundedResourceArrays"]

# A declaration whose Vulkan and OpenGL branches have become the same.
_SAME_BRANCHES = re.compile(r"^#ifdef VULKAN\n((?!#)[^\n]*\n)#else\n\1#endif\n", re.M)
_STAGES = {
    "vertex": "Vertex",
    "tessellation_control": "TessControl",
    "tessellation_evaluation": "TessEvaluation",
    "geometry": "Geometry",
    "fragment": "Fragment",
    "compute": "Compute",
}


def _stage_limit(stage, namespace):
    name = _STAGES.get(stage)
    if name is None:
        return None
    if namespace == "image":
        return f"gl_Max{name}ImageUniforms"
    # The fragment stage's constant predates the other stages and has no stage in its name.
    return f"gl_Max{'' if name == 'Fragment' else name}TextureImageUnits"


def _smallest(values):
    result = values[0]
    for value in values[1:]:
        result = f"min({result}, {value})"
    return result


class UnboundedResourceArrays:
    """The unsized arrays of one rendering that an index without a bound reaches.

    ``where`` maps each array to the function that has the index.
    """

    def __init__(self, where=None, buffers=()):
        self.where = dict(where or {})
        self.names = sorted(self.where)
        self.buffers = frozenset(buffers)

    @staticmethod
    def candidates(codegen, ast, names):
        """The arrays in ``names`` that the program only indexes and asks for their length.

        No parameter needs the length of one.
        """
        indexed = set()
        nodes = list(codegen.walk_ast(ast))
        for node in nodes:
            if isinstance(node, ArrayAccessNode) and isinstance(
                node.array_expr, IdentifierNode
            ):
                indexed.add(id(node.array_expr))
            elif isinstance(node, MemberAccessNode) and node.member == "length":
                indexed.add(id(node.object_expr))
        whole = {
            node.name
            for node in nodes
            if isinstance(node, IdentifierNode) and id(node) not in indexed
        }
        return {name for name in names if name not in whole}

    @staticmethod
    def placeholder(name):
        """The length the declaration is rendered with until every binding is known."""
        return f"CROSSGL_UNITS_{name}"

    def sizes(self):
        return {name: self.placeholder(name) for name in self.names}

    def finish(self, codegen, ast, target_stage, code):
        """The rendered ``code`` with the length of each array."""
        if not self.names:
            return code
        vulkan_only = vulkan_only_extension(code)
        if vulkan_only and not re.search(
            rf"^\s*#\s*extension\s+{NONUNIFORM_EXTENSION}\b", code, re.MULTILINE
        ):
            end = vulkan_only.end()
            extension = f"#extension {NONUNIFORM_EXTENSION} : require"
            code = f"{code[:end]}\n{extension}{code[end:]}"
        for name in self.names:
            if vulkan_only:
                size = ""
            elif name in self.buffers:
                size = self._macro(codegen, name)
                code = self._guarded(code, name, size)
            else:
                size = self._units(codegen, ast, target_stage, name)
            code = re.sub(rf"\b{re.escape(self.placeholder(name))}\b", size, code)
        if not vulkan_only:
            return code
        return _SAME_BRANCHES.sub(r"\1", code)

    def place_buffers(self, codegen, code):
        """Whether the program must be rendered again, with an array of buffers behind all other buffers.

        The source chose no binding for such an array, as Metal gives none to the pointers in a table.
        """
        if not self.buffers or vulkan_only_extension(code):
            return False
        for name in self.names:
            if name not in self.buffers or name in codegen.placed_buffer_arrays:
                continue
            record, above = self._buffers_above(codegen, name)
            if above:
                codegen.placed_buffer_arrays[name] = max(
                    item["binding"] + item["count"] for item in above
                )
                return True
        return False

    @staticmethod
    def _buffers_above(codegen, name):
        """The record of the array ``name``, and the records of the buffers that have a higher binding."""
        records = codegen.glsl_resource_binding_records
        record = next((item for item in records if item["name"] == name), None)
        if (
            record is None
            or not codegen.current_glsl_resource_binding_layouts_supported
        ):
            return record, []
        return record, [
            item
            for item in records
            if item is not record
            and item["namespace"] == record["namespace"]
            and item["binding"] >= record["binding"]
        ]

    def _macro(self, codegen, name):
        """The macro that holds the length of the array of buffers ``name``."""
        record, above = self._buffers_above(codegen, name)
        # GLSL ES takes constant indices of block arrays only.
        if record is None or codegen.glsl_version_is_es(
            codegen.current_glsl_version_line
        ):
            raise self._refusal(name)
        if above:
            other = above[0]["name"]
            advice = f", or give it a higher binding than {other}"
            raise self._refusal(name, "" if other in self.names else advice)
        return f"CROSSGL_BUFFERS_{re.sub(r'_+', '_', name).strip('_').upper()}"

    def _guarded(self, code, name, macro):
        """``code`` with the check for ``macro`` ahead of the declaration of the array ``name``."""
        guard = (
            f"/* CrossGL buffer array metadata: name={name}; required_override=true; "
            f"encoding_default=1; source_macro={macro} */\n"
            f"#ifndef {macro}\n#ifdef VULKAN\n#define {macro}\n#else\n"
            f'#error "the host binds this array of buffers: define {macro} with its length after #version"\n'
            "#endif\n#endif\n"
        )
        declaration = re.compile(
            rf"^[^\n]*\b{re.escape(self.placeholder(name))}\b", re.M
        )
        return declaration.sub(lambda found: guard + found[0], code, count=1)

    def _units(self, codegen, ast, target_stage, name):
        records = codegen.glsl_resource_binding_records
        record = next((item for item in records if item["name"] == name), None)
        if record is None or not self._names_units(codegen):
            raise self._refusal(name)
        others = [
            item
            for item in records
            if item is not record and item["namespace"] == record["namespace"]
        ]
        # Without a binding in the shader the host gives every texture its units, so the others are only counted.
        placed = codegen.current_glsl_resource_binding_layouts_supported
        binding = record["binding"] if placed else 0
        above = next(
            (item for item in others if placed and item["binding"] >= binding), None
        )
        if not placed and any(item["name"] in self.names for item in others):
            raise self._refusal(name)
        if above is not None:
            # A binding cannot help against a second such array, or a uniform that GLSL output adds for a sampler.
            added = {
                pair.get("uniform") for pair in codegen.combined_sampler_pairs or []
            }
            if above["name"] in added or above["name"] in self.names:
                raise self._refusal(name)
            raise self._refusal(
                name,
                f", or give it a higher binding than {above['name']}, so that it can take the units that are left",
            )
        namespace = "image" if record["kind"] == "image" else "texture"
        stages = (
            [target_stage] if target_stage else list(getattr(ast, "stages", None) or {})
        )
        limits = [
            _stage_limit(normalize_stage_name(stage), namespace) for stage in stages
        ]
        if not limits or None in limits:
            raise self._refusal(name)
        limit = _smallest(sorted(set(limits)))
        taken = sum(item["count"] for item in others)
        size = f"{limit} - {taken}" if taken else limit
        if namespace == "texture" and (binding == taken or not placed):
            return size
        total = (
            "gl_MaxImageUnits"
            if namespace == "image"
            else "gl_MaxCombinedTextureImageUnits"
        )
        return (
            f"min({size}, {total} - {binding})" if binding else f"min({size}, {total})"
        )

    @staticmethod
    def _names_units(codegen):
        """GLSL ES has the constants of every stage, and bindings, from 3.10 on."""
        line = codegen.current_glsl_version_line
        return (
            not codegen.glsl_version_is_es(line)
            or compared_version(codegen, codegen.glsl_version_number(line) or 0) >= 310
        )

    def _refusal(self, name, advice=""):
        return ResourceArrayIndexUnboundedError(
            f"the unsized resource array {name} is indexed in {self.where[name]} with a value whose "
            f"range gives the array no size; declare the array with a size{advice}",
            target="opengl",
        )


class OpenGLResourceArraySizeMixin:
    """Lengths of the unsized resource arrays of ``GLSLCodeGen``."""

    def collect_resource_array_size_hints(self, ast):
        texture_globals = self.collect_unsized_sampled_texture_globals(ast)
        texture_parameters = self.collect_unsized_sampled_texture_parameters(ast)
        buffer_globals = self.collect_unsized_structured_buffer_globals(ast)
        functions = self.collect_functions(ast)
        dynamic_sizes = DynamicIndexSizes(
            global_arrays=set(texture_globals) | set(buffer_globals),
            shared_globals=texture_globals,
            function_arrays=texture_parameters,
            functions=functions,
            constants=self.visible_literal_int_constants,
            target="opengl",
            unbounded=UnboundedResourceArrays.candidates(
                self, ast, set(texture_globals) | set(buffer_globals)
            ),
        )
        global_hints, function_hints = collect_resource_array_size_hints(
            global_arrays=texture_globals,
            function_arrays=texture_parameters,
            fixed_global_array_sizes=self.collect_fixed_resource_global_sizes(ast),
            fixed_function_array_sizes=self.collect_fixed_resource_parameter_sizes(ast),
            functions=functions,
            walk_nodes=self.walk_ast,
            expression_name=self.expression_name,
            literal_int_value=self.literal_int_value,
            visible_literal_int_constants=self.visible_literal_int_constants,
            function_call_name=self.function_call_name,
            initial_size=0,
            format_size=lambda size: str(size) if size > 1 else "",
            initial_literal_int_constants=self.initial_literal_int_constants,
            required_sizes=dynamic_sizes,
        )
        global_hints.update(
            self.collect_structured_buffer_global_array_size_hints(ast, function_hints)
        )
        buffer_sizes = dynamic_sizes.result()
        for name in sorted(set(buffer_globals) & set(buffer_sizes)):
            hint = str(global_hints.get(name) or "")
            if buffer_sizes[name] > (int(hint) if hint.isdigit() else 0):
                global_hints[name] = str(buffer_sizes[name])
        unbounded = UnboundedResourceArrays(dynamic_sizes.unbounded, buffer_globals)
        self.unbounded_resource_arrays = unbounded
        global_hints.update(unbounded.sizes())
        return global_hints, function_hints
