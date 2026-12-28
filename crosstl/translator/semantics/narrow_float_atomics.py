"""``atomicAdd`` on the 16-bit floats of a buffer, for targets that add only 32-bit ones.

CUDA declares ``atomicAdd(__half*, __half)`` and ``atomicAdd(__nv_bfloat16*, __nv_bfloat16)`` (``cuda_fp16.h`` and
``cuda_bf16.h``). HLSL, GLSL, Metal, OpenCL C, HIP, Slang, rust-gpu and Mojo have no such function. There the addition
exchanges the 32-bit word that holds the element, until no other invocation changed the word since it was read::

    f16 cgl_atomic_add_f16(ptr<u32> words, u32 at, f16 value) { ... atomicCompareExchange(words[at >> 1], ...) ... }

    atomicAdd(sums[i], x);    // cgl_atomic_add_f16((u32*)sums, u32(i), x);

The word's address has to be a multiple of four, which holds for a buffer of the host. A pointer that a function takes
counts as one if every call passes a whole buffer; an addition through another pointer keeps its refusal.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.hlsl_entry_arguments import rename_entry_arguments
from .hub_types import call_name, iter_functions
from .rewrite import child_slots, get_child, set_child
from .structured_layouts import _parse_helpers

__all__ = ["add_narrow_floats_in_words"]

_BRAIN = frozenset(
    {"metal", "directx", "vulkan", "spirv", "slang", "rust", "mojo"}
    | {"opencl", "cuda", "hip"}
)
_GLSL = frozenset({"opengl", "glsl", "gles", "essl"})
# The targets without an addition of their own; GLSL and WGSL keep a bfloat16 in a 32-bit float.
_TARGETS = {
    "bfloat16": _BRAIN,
    "f16": (_BRAIN | _GLSL) - {"cuda", "vulkan", "spirv"},
}
# Their word form knows a buffer by its name alone, which several entry points may use.
_NAMES_OF_THE_PROGRAM = frozenset({"directx", "vulkan", "spirv"})
_SPELLINGS = {
    "half": "f16",
    "float16": "f16",
    "float16_t": "f16",
    "bfloat": "bfloat16",
    "bfloat16_t": "bfloat16",
}
_HELPER = """
{type} {name}(ptr<u32> words, u32 at, {type} value) {{
    u32 shift = (at & 1u) * 16u;
    u32 seen = words[at >> 1];
    u32 old = seen;
    bool done = false;
    while (!done) {{
        old = seen;
        {type} sum = as_type<{type}>(u16((old >> shift) & 0xffffu)) + value;
        u32 next = (old & ~(0xffffu << shift)) | (u32(as_type<u16>(sum)) << shift);
        seen = atomicCompareExchange(words[at >> 1], old, next);
        done = seen == old;
    }}
    return as_type<{type}>(u16((old >> shift) & 0xffffu));
}}
"""


def _element(declared):
    """The 16-bit float in the buffer type ``declared``, or ``None``."""
    if isinstance(declared, A.ArrayType):
        element = declared.element_type
    elif isinstance(declared, (A.PointerType, A.ReferenceType)):
        element = getattr(declared, "pointee_type", None) or getattr(
            declared, "referenced_type", None
        )
        if isinstance(element, A.ArrayType):
            element = element.element_type
    else:
        arguments = getattr(declared, "generic_args", None) or []
        element = arguments[0] if len(arguments) == 1 else None
    name = str(getattr(element, "name", ""))
    name = _SPELLINGS[name] if name in _SPELLINGS else name
    return name if name in _TARGETS else None


def _calls(program):
    for node in program.walk():
        if isinstance(node, A.FunctionCallNode):
            yield node


class _Additions:
    def __init__(self, program, target):
        self.program, self.target = program, target
        self.functions = list(iter_functions(program))
        self.entries = [
            stage.entry_point
            for stage in (program.stages or {}).values()
            if getattr(stage, "entry_point", None) is not None
        ]
        # Buffers of two entry points may share a name.
        self.buffers = {
            (variable.get_annotation("entry_argument"), variable.name): _element(
                variable.var_type
            )
            for variable in program.global_variables or []
            if "StructuredBuffer" in str(getattr(variable.var_type, "name", ""))
            or {"buffer", "storage"} & set(map(str, variable.qualifiers or []))
        }
        self.helpers = {}
        self.names = {function.name for function in self.functions}

    def run(self):
        entries = {id(entry) for entry in self.entries}
        for function in [*self.functions, *self.entries]:
            if function.body is None:
                continue
            for node in function.body.walk():
                for field, key in list(child_slots(node)):
                    call = get_child(node, field, key)
                    if isinstance(call, A.FunctionCallNode):
                        made = self.replaced(call, function, id(function) in entries)
                        if made is not None:
                            set_child(node, field, key, made)
        self.program.functions[:0] = self.helpers.values()

    def replaced(self, call, function, is_entry):
        if call_name(call) != "atomicAdd" or len(call.arguments) != 2:
            return None
        place, value = call.arguments
        if not isinstance(place, A.ArrayAccessNode):
            return None
        root = place.array_expr
        if not isinstance(root, A.IdentifierNode):
            return None
        element = self.whole_buffer(root.name, function, is_entry, set())
        if element is None or self.target not in _TARGETS[element]:
            return None
        words = A.PointerType(A.PrimitiveType("u32"))
        index = A.FunctionCallNode(A.IdentifierNode("u32"), [place.index_expr])
        arguments = [A.PointerReinterpretNode(root, words), index, value]
        made = A.FunctionCallNode(A.IdentifierNode(self.helper(element)), arguments)
        made.source_location = call.source_location
        return made

    def whole_buffer(self, name, function, is_entry, seen):
        """The 16-bit float of the buffer that ``name`` is the start of in ``function``, or ``None``."""
        for node in function.body.walk():
            if isinstance(node, A.VariableNode) and node.name == name:
                return None
            if isinstance(node, A.AssignmentNode):
                target = node.target
                if isinstance(target, A.IdentifierNode) and target.name == name:
                    return None
        parameters = [parameter.name for parameter in function.parameters or []]
        if name not in parameters:
            for owner in (function.name if is_entry else None, None):
                if (owner, name) in self.buffers:
                    return self.buffers[owner, name]
            return None
        position = parameters.index(name)
        parameter = function.parameters[position]
        element = _element(parameter.param_type)
        if element is None or "workgroup" in map(str, parameter.qualifiers or []):
            return None
        if is_entry or id(function) in seen:
            return element
        seen.add(id(function))
        for caller in [*self.functions, *self.entries]:
            for call in _calls(caller.body) if caller.body is not None else ():
                if call_name(call) != function.name:
                    continue
                argument = call.arguments[position]
                if not isinstance(argument, A.IdentifierNode) or element != (
                    self.whole_buffer(
                        argument.name,
                        caller,
                        any(caller is entry for entry in self.entries),
                        seen,
                    )
                ):
                    return None
        return element

    def helper(self, element):
        if element not in self.helpers:
            base = name = f"cgl_atomic_add_{element}"
            count = 1
            while name in self.names:
                count += 1
                name = f"{base}_{count}"
            text = _HELPER.format(type=element, name=name)
            self.helpers[element] = _parse_helpers([text])[0]
        return self.helpers[element].name


def add_narrow_floats_in_words(program, target) -> None:
    """Write the atomic additions to 16-bit floats of ``program`` that ``target`` lacks as exchanges of words."""
    if any(target in targets for targets in _TARGETS.values()):
        if any(call_name(call) == "atomicAdd" for call in _calls(program)):
            if target in _NAMES_OF_THE_PROGRAM and (
                {"f16", "bfloat16"}
                & {_element(v.var_type) for v in program.global_variables or []}
            ):
                rename_entry_arguments(program)
            _Additions(program, target).run()
