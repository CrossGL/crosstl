"""rust-gpu entry-point resource parameters, as the CrossGL declarations every generator binds.

rust-gpu declares every resource of a shader as a parameter of its entry point. CrossGL declares them as variables
of the program, as GLSL, HLSL and Metal programs do, and the generators bind declarations; they do not take a
texture, a uniform block or workgroup memory as a parameter of a stage's ``main``. The importer therefore declares
these parameters beside the stage. Storage buffers normally stay on the entry point. Geometry stages with
explicit layouts declare them alongside other stage resources so they cannot be mistaken for stream parameters:

- ``#[spirv(workgroup)] tile: &mut [f32; 64]`` is workgroup memory, ``shared float tile[64];`` in the stage;
- a ``descriptor_set``/``binding`` image, sampler, acceleration structure or subpass input
  (``&Image!(2D, type=f32, sampled)``, ``&Sampler``) is the resource of the same type and bindings
  (``texture2D tex @ set(0) @ binding(3);``); a storage image keeps its ``format =`` as CrossGL's format attribute
  (``image2D img @ rgba32f @ ...``);
- ``#[spirv(uniform, ...)] params: &Params`` is the uniform value ``uniform Params params @ set(0) @ binding(3);``;
- ``#[spirv(push_constant)] pc: &Constants`` is ``uniform Constants pc @ push_constant;``;
- ``#[spirv(spec_constant(id = N, default = D))] scale: u32`` is the specialization constant
  ``const uint scale @ constant_id(N) = Du;``, declared in the program, where the generators look for
  specialization constants. rust-gpu's constant is 32 bits (``u32``), and ``D`` defaults to 0.

The body keeps the parameter's name (``sampler`` is renamed as it is for a parameter), so its reads resolve to the
declaration. Two entries that declare one specialization constant differently keep it a parameter, which the
generators refuse, instead of sharing one value.
"""

from __future__ import annotations

import re

from .import_tables import BARRIER_SEQUENCES
from .RustAst import AttributeNode, DereferenceNode, ReferenceNode, VariableNode
from .type_mapping import NUMERIC_TYPE

__all__ = ["RustEntryResourceMixin"]

_OPAQUE_TYPE = re.compile(
    r"^(?:[iu]?sampler\w*|sampler|[iu]?image\w*|[iu]?texture\w*|[iu]?subpassInput\w*|"
    r"accelerationStructure\w*|AccelerationStructure\w*|samplerShadow|samplerComparison)(?:\[\d*\])?$"
)
# The GLSL image format layout qualifiers (GLSL 4.60 section 4.4.7), which CrossGL spells as attributes. rust-gpu's
# ``Image!`` macro names the same formats in lower case.
_IMAGE_FORMATS = frozenset("""
    rgba32f rgba16f rg32f rg16f r11f_g11f_b10f r32f r16f rgba16 rgb10_a2 rgba8 rg16 rg8 r16 r8 rgba16_snorm
    rgba8_snorm rg16_snorm rg8_snorm r16_snorm r8_snorm rgba32i rgba16i rgba8i rg32i rg16i rg8i r32i r16i r8i
    rgba32ui rgba16ui rgb10_a2ui rgba8ui rg32ui rg16ui rg8ui r32ui r16ui r8ui r64ui r64i
    """.split())
_SPEC_CONSTANT_TYPES = frozenset({"uint"})


def _integer_literal(value):
    """The value of the Rust ``u32`` literal ``value`` (``0x5007`` -> 20487), else ``None``."""
    text = str(value)
    if re.fullmatch(r"\d+", text):
        number = int(text)
    elif re.fullmatch(r"0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+", text):
        number = int(text, 0)
    else:
        return None
    return number if number <= 0xFFFFFFFF else None


_ALIAS_STEPS = 16


class RustEntryResourceMixin:
    """Declares the resource parameters of rust-gpu entry points beside their stage."""

    def reset_entry_resource_declarations(self):
        self.entry_stage_declarations = []
        self.entry_prologue = []
        self.entry_hit_attribute = None
        self.entry_element_spellings = {}
        self.entry_element_copies = {}
        self.entry_attributes = ""
        self.entry_program_declarations = []
        self.entry_workgroup_names = set()
        self.entry_block_names = set()

    def refuse_workgroup_helper_arguments(self, function_name, args):
        """Refuse passing an entry's workgroup memory to a function the program declares.

        rust-gpu passes ``&mut`` workgroup memory by reference, so a helper reads and writes the memory every
        invocation of the workgroup shares. A CrossGL ``inout`` parameter copies its argument in and out instead,
        which hides the other invocations' writes from the helper and overwrites them when it returns.
        """
        names = getattr(self, "entry_workgroup_names", None)
        if not names or not self.is_user_defined_function(function_name):
            return
        for arg in args or []:
            while isinstance(arg, (ReferenceNode, DereferenceNode)):
                arg = arg.expression
            name = arg.name if isinstance(arg, VariableNode) else arg
            if isinstance(name, str) and name in names:
                self.refuse_import(
                    f"workgroup memory '{name}' passed to '{function_name}': CrossGL passes it as an inout copy, "
                    "which neither sees nor keeps the other invocations' writes",
                    placeholder="0",
                )
                return

    def barrier_sequence(self, call):
        """The CrossGL barrier statements of a ``*_memory_barrier_with_group_sync()`` statement, else ``None``."""
        if getattr(call, "args", None) or not isinstance(call.name, str):
            return None
        return BARRIER_SEQUENCES.get(self.map_function(call.name))

    def spirv_attribute_args(self, param):
        """The arguments of ``param``'s ``#[spirv(...)]`` attributes, in order."""
        args = []
        for attr in self.effective_attributes(getattr(param, "attributes", None) or []):
            if isinstance(attr, AttributeNode) and attr.name == "spirv":
                args.extend(str(arg) for arg in attr.args)
        return args

    def sized_storage_element(self, param, shader_type):
        """The structure a ``&T`` storage buffer parameter of an entry point holds one of, else ``None``."""
        if shader_type is None or "storage_buffer" not in self.spirv_attribute_args(
            param
        ):
            return None
        rust_type = re.sub(
            r"^&\s*(?:'\w+\s+)?(?:mut\s+)?", "", str(param.vtype or "").strip()
        )
        return rust_type if self.is_sized_storage_value(rust_type) else None

    def declare_entry_resource_parameter(
        self, param, param_type, name, semantic, shader_type
    ):
        """Declare the resource parameter ``param`` of an entry point beside its stage; ``False`` keeps it a parameter.

        ``param_type`` is its CrossGL type, ``name`` the CrossGL name the body uses and ``semantic`` the
        ``@ set(..) @ binding(..)`` attributes the importer writes for it.
        """
        args = self.spirv_attribute_args(param)
        if not args or ("storage_buffer" in args and shader_type != "geometry"):
            return False
        declarator = self.format_typed_declarator(param_type, name)
        if "storage_buffer" in args:
            layout = self.storage_buffer_layout(param, param_type)
            self.entry_stage_declarations.append(f"{declarator}{semantic}{layout};")
            return True
        if "workgroup" in args:
            self.entry_stage_declarations.append(f"shared {declarator};")
            self.entry_workgroup_names.add(name)
            return True
        if "spec_constant" in args:
            return self.declare_entry_spec_constant(args, param_type, name)
        if {"push_constant", "uniform"} & set(args) and self.is_bare_value(param_type):
            # A pushed vector or a uniform array is the one member of a block.
            block = self.crossgl_identifier(f"{name}_block", self.entry_block_names)
            self.entry_block_names.add(block)
            place = " @push_constant" if "push_constant" in args else semantic
            self.entry_stage_declarations.append(
                f"cbuffer {block}{place} {{ {declarator}; }}"
            )
            return True
        if "push_constant" in args:
            self.entry_stage_declarations.append(
                f"uniform {declarator} @ push_constant{self.push_constant_layout(param_type)};"
            )
            return True
        if "uniform" in args and self.placed_uniform(param_type):
            block = self.crossgl_identifier(f"{name}_block", self.entry_block_names)
            self.entry_block_names.add(block)
            self.entry_stage_declarations.append(
                f"cbuffer {block}{semantic} @buffer_layout(metal) {{ {declarator}; }}"
            )
            return True
        if "uniform" in args:
            self.entry_stage_declarations.append(f"uniform {declarator}{semantic};")
            return True
        if "binding" not in args and "descriptor_set" not in args:
            return False
        mapped = str(self.map_type(self.entry_alias_target(param_type))).strip()
        if not _OPAQUE_TYPE.match(mapped.replace(" ", "")):
            return False
        image_format = self.entry_image_format(param)
        format_attribute = f" @ {image_format}" if image_format else ""
        self.entry_stage_declarations.append(
            f"{declarator}{format_attribute}{semantic};"
        )
        return True

    def is_bare_value(self, param_type):
        """Whether a block of CrossGL type ``param_type`` is an array, a number, a vector or a matrix, not a structure."""
        mapped = str(self.map_type(self.entry_alias_target(param_type))).strip()
        return "[" in mapped or NUMERIC_TYPE.fullmatch(mapped) is not None

    def declare_entry_spec_constant(self, args, param_type, name):
        type_name = str(self.map_type(param_type)).strip()
        spec_id = self.attribute_arg_value(args, "id")
        if type_name not in _SPEC_CONSTANT_TYPES or spec_id is None:
            return False
        default = self.attribute_arg_value(args, "default")
        spec_id = _integer_literal(
            self.normalize_attribute_metadata_value(str(spec_id))
        )
        default = _integer_literal(
            self.normalize_attribute_metadata_value(str(default or "0"))
        )
        if spec_id is None or default is None:
            return False
        declaration = f"const uint {name} @ constant_id({spec_id}) = {default}u;"
        declared = getattr(self, "entry_program_constants", None)
        if declared is None:
            declared = self.entry_program_constants = {}
        previous = declared.get(name)
        if previous is not None and previous != declaration:
            return False
        if previous is None:
            declared[name] = declaration
            self.entry_program_declarations.append(declaration)
        return True

    def entry_image_array_type(self, param_type):
        """Expose the array to indexing when an entry parameter names an alias of an image array."""
        if not isinstance(param_type, str):
            return param_type
        resolved = self.entry_alias_target(param_type)
        if resolved != param_type:
            array = self.split_array_type(resolved)
            if array:
                element = self.entry_alias_target(array[0])
                if self.parse_image_macro_type(element):
                    return element + array[1]
        return param_type

    def entry_image_format(self, param):
        """The CrossGL format attribute of a storage image parameter (``rgba32f``), else ``None``."""
        raw_type = str(getattr(param, "vtype", "") or "").strip()
        raw_type = re.sub(r"^&\s*(?:'\w+\s+)?(?:mut\s+)?", "", raw_type)
        image_type = self.entry_alias_target(raw_type)
        # The format belongs to every element of a descriptor array. The array
        # itself and the element may name type aliases independently.
        array = self.split_array_type(image_type)
        if array:
            image_type = self.entry_alias_target(array[0])
        config = self.parse_image_macro_type(image_type)
        if not config or config.get("sampled") is not False:
            return None
        image_format = str(config.get("format") or "").rsplit("::", 1)[-1].strip()
        image_format = image_format.lower()
        return image_format if image_format in _IMAGE_FORMATS else None

    def entry_alias_target(self, type_name):
        """``type_name`` with its ``type Name = ...;`` aliases resolved (``Image2d`` -> ``Image!(2D, ...)``)."""
        seen = set()
        # A path may resolve to a longer type of the same last name (``type D<'a> = m::D<L<'a>>;``) without end.
        while (
            isinstance(type_name, str)
            and type_name not in seen
            and len(seen) < _ALIAS_STEPS
        ):
            seen.add(type_name)
            target = self.resolve_type_alias_target(type_name.strip())
            if not isinstance(target, str):
                break
            type_name = target
        return type_name
