"""Keep signed stencil calculations behind the unsigned SV_StencilRef stage boundary."""

from .stage_utils import (
    exports_stencil_reference,
    is_parameter_direction,
    is_stencil_reference,
)


def stencil_boundary(codegen, stage, decorated, return_type, semantic, parameters):
    if (
        not decorated
        or not stage
        or codegen.slang_shader_stage_name(stage) != "fragment"
    ):
        return None
    if not exports_stencil_reference(
        codegen, return_type, semantic, parameters, codegen.slang_semantic_key
    ):
        return None
    return _StencilBoundary(codegen, return_type, semantic, parameters)


class _StencilBoundary:
    """DXIL requires uint. Slang lowers uint and int alike to SPIR-V's signed stencil word."""

    def __init__(self, codegen, return_type, semantic, parameters):
        self.codegen = codegen
        self.parameters = parameters
        self.definitions = []
        self.outputs = {}
        self.return_type, self.convert = self._output(return_type, semantic)

    def _name(self, candidate):
        names = self.codegen.stencil_names
        if not names:
            names.update(
                self.codegen.user_symbol_names,
                self.codegen.structs_by_name,
                self.codegen.slang_variable_names,
            )
        names.update(getattr(param, "name", None) for param in self.parameters)
        name = self.codegen.unique_stage_entry_name(candidate, names)
        names.add(name)
        return name

    def _output(self, type_name, semantic):
        gen = self.codegen
        if is_stencil_reference(
            semantic, gen.slang_semantic_key
        ) and gen.is_slang_int_scalar_type(type_name):
            return "uint", "uint"
        struct = gen.structs_by_name.get(type_name)
        if struct is None:
            return type_name, None
        if type_name in self.outputs:
            return self.outputs[type_name]

        # Project only structures on a path to a signed output. The original
        # type still owns all intermediate calculations and helper calls.
        self.outputs[type_name] = (type_name, None)
        overrides = {}
        values = []
        for member in struct.members:
            field_type, convert = self._output(
                gen.slang_struct_member_type_name(member),
                gen.semantic_from_node(member),
            )
            value = f"source.{member.name}"
            if convert:
                overrides[member.name] = field_type
                value = f"{convert}({value})"
            values.append(value)
        if overrides:
            exported = self._name(f"CGLStencil{type_name}")
            pack = self._name(f"cglPackStencil{type_name}")
            self.definitions.append(
                gen.generate_struct(
                    struct, export_name=exported, export_types=overrides
                )
                + f"\n\n{exported} {pack}({type_name} source)\n{{\n"
                + "    return { "
                + ", ".join(values)
                + " };\n}\n\n"
            )
            self.outputs[type_name] = (exported, pack)
        return self.outputs[type_name]

    def parameter(self, param, type_name, semantic, locals_):
        if is_parameter_direction(param, "out"):
            exported, convert = self._output(type_name, semantic)
            if convert:
                output = self._name(f"cglStencil_{param.name}")
                locals_.append(f"{type_name} {param.name};")
                # defer also runs before each early return.
                locals_.append(f"defer {output} = {convert}({param.name});")
                return exported, output
        return type_name, param.name
