"""Base-inclusive vertex reads on Slang's target-dependent SV_VertexID."""

from ..semantics.hub_types import call_name
from .signed_input_reads import plain_signed_input

# slangc subtracts BaseVertex on Vulkan. Read VertexIndex itself on direct SPIR-V,
# and undo the subtraction when slangc goes through GLSL. Metal and WGSL already
# supply the inclusive index. HLSL keeps its existing zero-base contract without
# requiring SV_StartVertexLocation (Shader Model 6.8).
_HELPER = """int {name}(int index)
{{
    __target_switch
    {{
    case spirv:
        return spirv_asm {{
            result:$$int = OpLoad builtin(VertexIndex:int);
        }};
    case glsl:
        __intrinsic_asm "int(uint($0) + uint(gl_BaseVertex))";
    default:
        return index;
    }}
}}"""


def slang_vertex_index(codegen, node):
    helper = codegen.helper_function_name("crosstl_vertex_index")
    codegen.register_helper_function(helper, _HELPER.format(name=helper))
    index = plain_signed_input(
        node.arguments[0],
        codegen.generate_expression_without_expected(node.arguments[0]),
    )
    value = f"{helper}({index})"
    target = codegen.convert_type(call_name(node))
    return value if target == "int" else f"{target}({value})"
