"""Reverse code generator that emits CrossGL from Mojo AST nodes."""

import re

from crosstl.translator.renames import renamed

from ..comma_expressions import crossgl_tuple_literal
from ..import_refusals import ImportRefusalMixin, MojoImportRefused
from .math_constants import imported_math_constants
from .mojo_arrays import (
    ARRAY_RULES,
    array_declaration,
    array_fill_statements,
    array_value,
    is_array_constructor,
    is_array_type_text,
    mojo_array_type,
)
from .mojo_atomics import (
    ATOMIC_RULES,
    POINTER_RULES,
    atomic_values_are_read,
    pointed_memory,
)
from .mojo_bit_functions import BIT_RULES
from .mojo_compile_time import resolve_compile_time_names
from .mojo_floor_division import (
    floor_division,
    floor_division_assignment,
    non_negative_names,
)
from .mojo_generic_functions import generic_types
from .mojo_generic_structures import instantiate_structures
from .mojo_group_functions import GROUP_RULES, GROUP_VALUES
from .mojo_layout_tensors import lower_layout_tensors
from .mojo_library_calls import MojoLibraryCalls
from .mojo_math_functions import MATH_RULES
from .mojo_narrow_integers import wrapped_narrow_result
from .mojo_parameter_values import (
    instantiate_launched_kernels,
    instantiate_parameter_values,
)
from .mojo_simd_methods import SIMD_RULES, bool_vector_not, whole_vector_comparison
from .mojo_stack_allocations import stack_allocation_declaration
from .mojo_statements import array_loop_header, tuple_statements
from .mojo_structure_methods import (
    collect_methods,
    constructed_structure,
    item_assignment,
    lower_structure_methods,
    method_call,
    method_names_used,
    operator_assignment,
    operator_call,
)
from .mojo_sync_calls import uses_barrier_tokens
from .mojo_value_types import (
    INDEX_VALUES,
    MojoValueTypes,
    pointer_element,
    pointer_type,
)
from .MojoAst import *
from .MojoLexer import *
from .MojoParser import *
from .pointer_kernels import (
    POINTER_KERNEL_BUILTINS,
    is_pointer_kernel,
    is_pointer_kernel_program,
    packed_argument_fields,
    pointer_kernel_header,
    pointer_kernel_method_call,
    refuse_parametric_call,
    top_level_program,
)

# ``Scalar[D]`` is ``SIMD[D, 1]`` (Mojo's builtin/simd.mojo).
_SCALAR = re.compile(r"^(?:Scalar|SIMD)\[\s*(DType\.\w+)\s*(?:,\s*1\s*)?\]$")
# The methods of ``DeviceContext`` that take a kernel as their first parameter.
_KERNEL_LAUNCHES = frozenset(
    {
        "enqueue_function",
        "enqueue_function_checked",
        "enqueue_function_unchecked",
        "enqueue_function_experimental",
        "compile_function",
        "compile_function_checked",
        "compile_function_unchecked",
        "compile_function_experimental",
    }
)


class MojoToCrossGLConverter(MojoLibraryCalls, MojoValueTypes, ImportRefusalMixin):
    """Serialize Mojo backend AST nodes back into CrossGL source."""

    IMPORT_REFUSAL_TYPE = MojoImportRefused
    LIBRARY_RULES = {
        **ARRAY_RULES,
        **ATOMIC_RULES,
        **POINTER_RULES,
        **BIT_RULES,
        **GROUP_RULES,
        **MATH_RULES,
        **SIMD_RULES,
    }
    LIBRARY_VALUES = GROUP_VALUES

    VERTEX_ATTRIBUTES = {"vertex", "vertex_main", "vertex_shader"}
    FRAGMENT_ATTRIBUTES = {"fragment", "fragment_main", "fragment_shader"}
    COMPUTE_ATTRIBUTES = {"compute", "compute_main", "compute_shader"}
    SHADER_STAGE_ATTRIBUTES = (
        VERTEX_ATTRIBUTES | FRAGMENT_ATTRIBUTES | COMPUTE_ATTRIBUTES
    )
    IMPORT_MODULE_MAP = {
        "math": "math",
        "std.math": "math",
        "std.math.math": "math",
        "simd": "simd",
    }
    MATRIX_TYPE_PATTERN = re.compile(r"^Matrix\[(DType\.\w+),\s*(\d+),\s*(\d+)\]$")
    MLIR_BACKTICK_TYPE_PATTERN = re.compile(r"^__mlir_type\.`((?:[^`\\]|\\.)*)`$")
    MLIR_DOT_TYPE_EXPRESSION_PATTERN = re.compile(r"__mlir_type\.`((?:[^`\\]|\\.)*)`")
    MLIR_BRACKET_TYPE_EXPRESSION_PATTERN = re.compile(
        r"__mlir_type\[`((?:[^`\\]|\\.)*)`\]"
    )
    BACKTICK_IDENTIFIER_PATTERN = re.compile(r"^`((?:[^`\\]|\\.)*)`$")
    INLINE_IF_TYPE_PATTERN = re.compile(
        r"(?P<true>\([^,\[\]]+\)|[A-Za-z_][A-Za-z0-9_.]*|\d+(?:\.\d+)?)"
        r"\s+if\s+"
        r"(?P<condition>[^,\[\]]+?)"
        r"\s+else\s+"
        r"(?P<false>\([^,\[\]]+\)|[A-Za-z_][A-Za-z0-9_.]*|\d+(?:\.\d+)?)"
    )
    NUMERIC_LITERAL_PATTERN = re.compile(
        r"^(?:"
        r"0[xX][0-9a-fA-F_]+|"
        r"0[bB][01_]+|"
        r"0[oO][0-7_]+|"
        r"(?:(?:\d[\d_]*)?\.\d[\d_]*|\d[\d_]*\.|\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?"
        r")$"
    )
    STRING_LITERAL_PREFIXES = {
        "r",
        "R",
        "t",
        "T",
        "rt",
        "rT",
        "Rt",
        "RT",
        "tr",
        "tR",
        "Tr",
        "TR",
    }
    MATRIX_DTYPE_PREFIXES = {
        "DType.float16": "half",
        "DType.float32": "mat",
        "DType.float64": "dmat",
    }
    MLIR_TYPE_MAP = {
        "!kgen.none": "void",
        "!kgen.string": "String",
        "bf16": "half",
        "f16": "half",
        "f32": "float",
        "f64": "double",
        "i1": "bool",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int",
        "i64": "int64_t",
        "index": "int",
    }
    CROSSGL_RESERVED_IDENTIFIERS = {
        "as",
        "async",
        "await",
        "bool",
        "box",
        "break",
        "buffer",
        "case",
        "cbuffer",
        "char",
        "class",
        "compute",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "elif",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "fragment",
        "from",
        "fn",
        "geometry",
        "global",
        "half",
        "if",
        "impl",
        "import",
        "in",
        "interface",
        "internal",
        "kernel",
        "layout",
        "let",
        "local",
        "loop",
        "match",
        "module",
        "move",
        "mut",
        "namespace",
        "priv",
        "protected",
        "pub",
        "ref",
        "return",
        "safe",
        "shader",
        "shared",
        "static",
        "string",
        "struct",
        "switch",
        "tessellation",
        "threadgroup",
        "trait",
        "uniform",
        "unsafe",
        "use",
        "var",
        "vertex",
        "void",
        "while",
        "workgroup",
        "yield",
    }
    MOJO_GPU_BUILTIN_MAP = {
        "block_idx": "gl_WorkGroupID",
        "block_dim": "gl_WorkGroupSize",
        "thread_idx": "gl_LocalInvocationID",
        **POINTER_KERNEL_BUILTINS,
    }
    MOJO_DTYPE_TYPE_MAP = {
        "DType.float16": "half",
        "DType.float32": "float",
        "DType.float64": "double",
        "DType.int8": "int8_t",
        "DType.int16": "int16_t",
        "DType.int32": "int",
        "DType.int64": "int64_t",
        "DType.uint8": "uint8_t",
        "DType.uint16": "uint16_t",
        "DType.uint32": "uint",
        "DType.uint64": "uint64_t",
        "DType.bool": "bool",
    }

    def __init__(self):
        self.user_function_names = set()
        self.user_function_arities = {}
        self.imported_module_aliases = {}
        self.imported_function_aliases = {}
        self.dtype_aliases = {}
        self.selected_gpu_kernel_names = set()
        self.reachable_gpu_function_names = set()
        self.current_function_is_mojo_gpu_kernel = False
        self.current_function_is_stage_entry = False
        # The function being rendered; a function a kernel calls reads the GPU index values as the kernel does.
        self.current_function_name = None
        # Whether every kernel the program launches is a pointer kernel (pointer_kernels.py).
        self.pointer_kernel_program = False
        self.packed_argument_fields = {}
        self.force_typed_declarations = False
        # The CrossGL type parameters of the function being rendered, by the Mojo type text each stands for.
        self.generic_type_names = {}
        self.structure_methods = {}
        # The locals of that function that never hold a negative value (mojo_floor_division.py).
        self.non_negative_locals = frozenset()
        self.scoped_value_names = []
        self.reset_value_types(None)
        self.reset_library_calls(None)
        self.function_body_depth = 0
        self.named_result_stack = []
        self.loop_else_guard_counter = 0
        self.loop_else_guard_stack = []
        self.type_map = {
            # Scalar Types
            "void": "void",
            "None": "void",
            "Int": "int",
            "Int8": "int8_t",
            "Int16": "int16_t",
            "Int32": "int",
            "Int64": "int64_t",
            "UInt": "uint",
            "UInt8": "uint8_t",
            "UInt16": "uint16_t",
            "UInt32": "uint",
            "UInt64": "uint64_t",
            "Float": "float",
            "Float16": "half",
            "Float32": "float",
            "Float64": "double",
            "Bool": "bool",
            # Vector Types (Mojo SIMD types)
            "SIMD[DType.float32, 2]": "vec2",
            "SIMD[DType.float32, 3]": "vec3",
            "SIMD[DType.float32, 4]": "vec4",
            "SIMD[DType.float64, 2]": "dvec2",
            "SIMD[DType.float64, 3]": "dvec3",
            "SIMD[DType.float64, 4]": "dvec4",
            "SIMD[DType.int32, 2]": "ivec2",
            "SIMD[DType.int32, 3]": "ivec3",
            "SIMD[DType.int32, 4]": "ivec4",
            "SIMD[DType.uint32, 2]": "uvec2",
            "SIMD[DType.uint32, 3]": "uvec3",
            "SIMD[DType.uint32, 4]": "uvec4",
            "SIMD[DType.bool, 2]": "bvec2",
            "SIMD[DType.bool, 3]": "bvec3",
            "SIMD[DType.bool, 4]": "bvec4",
            # Matrix Types
            "Matrix[DType.float32, 2, 2]": "mat2",
            "Matrix[DType.float32, 3, 3]": "mat3",
            "Matrix[DType.float32, 4, 4]": "mat4",
            "Matrix[DType.float16, 2, 2]": "half2x2",
            "Matrix[DType.float16, 3, 3]": "half3x3",
            "Matrix[DType.float16, 4, 4]": "half4x4",
            # Texture Types (hypothetical Mojo texture types)
            "Texture2D": "sampler2D",
            "TextureCube": "samplerCube",
            "Texture3D": "sampler3D",
            # Common simplified aliases
            "float2": "vec2",
            "float3": "vec3",
            "float4": "vec4",
            "int2": "ivec2",
            "int3": "ivec3",
            "int4": "ivec4",
            "uint2": "uvec2",
            "uint3": "uvec3",
            "uint4": "uvec4",
            "bool2": "bvec2",
            "bool3": "bvec3",
            "bool4": "bvec4",
            "mat2": "mat2",
            "mat3": "mat3",
            "mat4": "mat4",
        }

        self.semantic_map = {
            # Vertex attributes
            "position": "Position",
            "normal": "Normal",
            "tangent": "Tangent",
            "binormal": "Binormal",
            "texcoord": "TexCoord",
            "texcoord0": "TexCoord0",
            "texcoord1": "TexCoord1",
            "texcoord2": "TexCoord2",
            "texcoord3": "TexCoord3",
            "color": "Color",
            "color0": "Color0",
            "color1": "Color1",
            "color2": "Color2",
            "color3": "Color3",
            # Built-in variables
            "vertex_id": "gl_VertexID",
            "instance_id": "gl_InstanceID",
            "gl_position": "gl_Position",
            "gl_fragcolor": "gl_FragColor",
            "gl_fragdepth": "gl_FragDepth",
            "gl_frontfacing": "gl_IsFrontFace",
            "gl_pointcoord": "gl_PointCoord",
            "gl_primitiveId": "gl_PrimitiveID",
        }

        self.function_map = {
            # Math functions
            "math.sqrt": "sqrt",
            "math.pow": "pow",
            "math.sin": "sin",
            "math.cos": "cos",
            "math.tan": "tan",
            "math.abs": "abs",
            "math.floor": "floor",
            "math.ceil": "ceil",
            "math.exp": "exp",
            "math.fma": "fma",
            "math.fract": "fract",
            "math.log": "log",
            "math.fmod": "fmod",
            "fmod": "fmod",
            "power": "pow",
            "rsqrt": "inversesqrt",
            "math.rsqrt": "inversesqrt",
            "lerp": "mix",
            "math.lerp": "mix",
            "math.min": "min",
            "math.max": "max",
            "math.clamp": "clamp",
            # SIMD functions
            "dot_product": "dot",
            "cross_product": "cross",
            "magnitude": "length",
            "simd.dot": "dot",
            "simd.cross": "cross",
            "simd.normalize": "normalize",
            "simd.length": "length",
            "simd.reflect": "reflect",
            "simd.refract": "refract",
        }

    def generate(self, ast):
        """Render ``ast`` as CrossGL; raise :class:`MojoImportRefused` if a construct has no CrossGL form."""
        return self.refusals.run(self.render_program, ast)

    def render_program(self, ast):
        lower_layout_tensors(ast, self.refuse_import)
        self.atomic_values_read = atomic_values_are_read(ast)
        self.user_function_arities = self.collect_user_function_arities(ast)
        self.user_function_names = set(self.user_function_arities)
        self.imported_module_aliases = self.collect_imported_module_aliases(ast)
        self.imported_function_aliases = self.collect_imported_function_aliases(
            getattr(ast, "includes", []) or []
        )
        self.math_constants = imported_math_constants(ast)
        self.dtype_aliases = {}
        self.dtype_aliases = self.collect_dtype_aliases(ast)
        instantiate_launched_kernels(ast, _KERNEL_LAUNCHES, self.refuse_import)
        self.selected_gpu_kernel_names = self.select_gpu_kernel_function_names(ast)
        if is_pointer_kernel_program(ast, self.selected_gpu_kernel_names):
            instantiate_parameter_values(ast, self.refuse_import)
            instantiate_structures(ast, self.refuse_import)
            structures = {
                node.name for node in ast.functions if isinstance(node, StructNode)
            }
            resolve_compile_time_names(
                ast, lambda name: name in structures or name in self.type_map
            )
            lower_structure_methods(ast)
            self.user_function_arities = self.collect_user_function_arities(ast)
            self.user_function_names = set(self.user_function_arities)
        self.structure_methods = collect_methods(ast)
        self.fixed_block_size = None
        self.reads_other_dimensions = any(
            isinstance(node, MemberAccessNode)
            and node.member in {"y", "z"}
            and getattr(node.object, "name", None) in INDEX_VALUES
            for node in self.iter_ast_nodes(ast.functions)
        )
        self.reachable_gpu_function_names = self.collect_reachable_gpu_function_names(
            ast, self.selected_gpu_kernel_names
        )
        self.pointer_kernel_program = is_pointer_kernel_program(
            ast, self.selected_gpu_kernel_names
        )
        self.scoped_value_names = []
        self.reset_library_calls(ast)
        # A MAX phase token has type Int. Preserve all 64 bits even across
        # explicitly typed locals and helper parameters in the same program.
        self.type_map["Int"] = "int64_t" if uses_barrier_tokens(self, ast) else "int"
        self.reset_value_types(ast)
        self.packed_argument_fields = packed_argument_fields(self, ast)
        global_value_names = [
            getattr(variable, "name", None)
            for variable in getattr(ast, "global_variables", []) or []
            if isinstance(variable, (VariableDeclarationNode, VariableNode))
        ]
        self.push_value_scope(global_value_names)
        for variable in getattr(ast, "global_variables", []) or []:
            if isinstance(variable, VariableDeclarationNode):
                self.remember_declared_type(variable)
        try:
            code = self.with_library_functions(self.generate_shader(ast))
        finally:
            self.pop_value_scope()
        if self.pointer_kernel_program:
            if self.fixed_block_size:
                code = code.replace(
                    "@host_workgroup_size",
                    f"@workgroup_size({self.fixed_block_size}, 1, 1)",
                )
            return top_level_program(code)
        return code

    def fix_block_size(self, size) -> bool:
        """Give the program's kernel a workgroup of ``size`` threads along x; ``False`` where that is not its block.

        A call that combines a block's values names the number of its threads, and not how the host arranges them.
        A kernel that reads an index along y or z has a block of more dimensions.
        """
        if len(self.selected_gpu_kernel_names) != 1 or self.reads_other_dimensions:
            return False
        if self.fixed_block_size not in {None, size}:
            return False
        self.fixed_block_size = size
        return True

    def generate_shader(self, ast):
        code = "shader main {\n"
        kernel_names = set(self.selected_gpu_kernel_names)

        if not kernel_names and hasattr(ast, "functions") and ast.functions:
            imports = [f for f in ast.functions if isinstance(f, ImportNode)]
            if imports:
                code += "    // Imports\n"
                for imp in imports:
                    code += f"    {self.generate_import_comment(imp)}\n"
                code += "\n"

        if hasattr(ast, "functions"):
            structs = [f for f in ast.functions if isinstance(f, StructNode)]
            for struct_node in structs:
                code += self.generate_struct_like_declaration(
                    struct_node.name,
                    struct_node.members,
                )

            classes = [f for f in ast.functions if isinstance(f, ClassNode)]
            for class_node in classes:
                code += self.generate_struct_like_declaration(
                    class_node.name,
                    class_node.members,
                )

        if hasattr(ast, "functions"):
            cbuffers = [f for f in ast.functions if isinstance(f, ConstantBufferNode)]
            if cbuffers:
                code += "    // Constant Buffers\n"
                for cbuffer in cbuffers:
                    code += self.generate_constant_buffer(cbuffer)

        globals_code = (
            self.generate_selected_gpu_kernel_global_variables(ast, kernel_names)
            if kernel_names
            else self.generate_global_variables(ast)
        )
        if globals_code:
            code += globals_code

        if hasattr(ast, "functions"):
            functions = [f for f in ast.functions if isinstance(f, FunctionNode)]
            for struct_node in [f for f in ast.functions if isinstance(f, StructNode)]:
                functions.extend(getattr(struct_node, "methods", []))
            for class_node in [f for f in ast.functions if isinstance(f, ClassNode)]:
                functions.extend(getattr(class_node, "methods", []))
            for extension_node in [
                f for f in ast.functions if isinstance(f, ExtensionNode)
            ]:
                functions.extend(getattr(extension_node, "methods", []))
            if kernel_names:
                functions_by_name = {
                    getattr(func, "name", None): func
                    for func in functions
                    if getattr(func, "name", None)
                }
                for func in functions:
                    if (
                        getattr(func, "name", None) in self.reachable_gpu_function_names
                        and getattr(func, "name", None) not in kernel_names
                    ):
                        code += self.generate_function(func, indent=1)
                for kernel_name in sorted(kernel_names):
                    func = functions_by_name.get(kernel_name)
                    if func is None:
                        continue
                    if is_pointer_kernel(func):
                        # A pointer kernel is a compute entry of its own (pointer_kernels.py).
                        code += self.generate_function(func, indent=1)
                        continue
                    code += "    // Compute Shader\n"
                    code += "    compute {\n"
                    code += self.generate_function(func, indent=2, stage_entry=True)
                    code += "    }\n\n"
                code += "}\n"
                return code
            for func in functions:
                if (
                    func.qualifier == "vertex"
                    or self.has_vertex_attribute(func)
                    or "vertex" in func.name
                ):
                    code += "    // Vertex Shader\n"
                    code += "    vertex {\n"
                    code += self.generate_function(func, indent=2, stage_entry=True)
                    code += "    }\n\n"
                elif (
                    func.qualifier == "fragment"
                    or self.has_fragment_attribute(func)
                    or "fragment" in func.name
                ):
                    code += "    // Fragment Shader\n"
                    code += "    fragment {\n"
                    code += self.generate_function(func, indent=2, stage_entry=True)
                    code += "    }\n\n"
                elif (
                    func.qualifier == "compute"
                    or self.has_compute_attribute(func)
                    or "compute" in func.name
                ):
                    code += "    // Compute Shader\n"
                    code += "    compute {\n"
                    code += self.generate_function(func, indent=2, stage_entry=True)
                    code += "    }\n\n"
                else:
                    code += self.generate_function(func, indent=1)

        code += "}\n"
        return code

    def collect_dtype_aliases(self, ast):
        aliases = {}
        for variable in getattr(ast, "global_variables", []) or []:
            if not isinstance(variable, VariableDeclarationNode):
                continue
            name = getattr(variable, "name", None)
            if not isinstance(name, str):
                continue
            dtype_name = self.mojo_dtype_name(getattr(variable, "initial_value", None))
            if dtype_name:
                aliases[name] = dtype_name
        return aliases

    def mojo_dtype_name(self, node):
        if isinstance(node, str):
            return node if node.startswith("DType.") else None
        if (
            isinstance(node, MemberAccessNode)
            and isinstance(node.object, VariableNode)
            and node.object.name == "DType"
            and isinstance(node.member, str)
        ):
            return f"DType.{node.member}"
        if isinstance(node, VariableNode):
            return self.dtype_aliases.get(node.name)
        return None

    def select_gpu_kernel_function_names(self, ast):
        functions = [
            node
            for node in getattr(ast, "functions", [])
            if isinstance(node, FunctionNode)
        ]
        function_names = {function.name for function in functions}
        launched = set()

        for function in functions:
            for node in self.iter_ast_nodes(function):
                launched_name = self.mojo_enqueue_function_kernel_name(node)
                if launched_name in function_names:
                    launched.add(launched_name)

        selected = launched & function_names
        selected.discard("main")
        if selected:
            return selected

        if "main" in function_names:
            return set()

        return {
            function.name
            for function in functions
            if self.is_standalone_mojo_gpu_kernel(function)
        }

    def is_standalone_mojo_gpu_kernel(self, function):
        return (
            getattr(function, "name", None)
            and self.function_has_mojo_gpu_resource_parameter(function)
            and self.expression_uses_mojo_gpu_builtins(function)
        )

    def function_has_mojo_gpu_resource_parameter(self, function):
        for parameter in getattr(function, "params", []) or []:
            param_type = getattr(parameter, "vtype", None)
            if isinstance(param_type, str) and param_type.startswith("TileTensor["):
                return True
        return is_pointer_kernel(function)

    def collect_reachable_gpu_function_names(self, ast, kernel_names):
        if not kernel_names:
            return set()
        functions = {
            node.name: node
            for node in getattr(ast, "functions", [])
            if isinstance(node, FunctionNode)
        }
        reachable = set(kernel_names)
        pending = list(kernel_names)
        while pending:
            function_name = pending.pop()
            function = functions.get(function_name)
            if function is None:
                continue
            for callee_name in self.collect_user_function_calls(function):
                if callee_name == "main" or callee_name in reachable:
                    continue
                if callee_name in functions:
                    reachable.add(callee_name)
                    pending.append(callee_name)
        return reachable

    def collect_user_function_calls(self, root):
        calls = set()
        for node in self.iter_ast_nodes(root):
            if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
                calls.add(node.name)
            elif isinstance(node, CallNode):
                callee = node.callee
                if isinstance(callee, VariableNode) and isinstance(callee.name, str):
                    calls.add(callee.name)
            if self.structure_methods:
                calls |= method_names_used(self, node)
        return calls

    def mojo_enqueue_function_kernel_name(self, node):
        if not isinstance(node, CallNode) or not isinstance(
            node.callee, ArrayAccessNode
        ):
            return None
        callee_array = node.callee.array
        if not (
            isinstance(callee_array, MemberAccessNode)
            and callee_array.member in _KERNEL_LAUNCHES
        ):
            return None
        index = node.callee.index
        if isinstance(index, VariableNode):
            return index.name
        if isinstance(index, TupleNode) and index.elements:
            # ``enqueue_function[kernel, kernel]`` names the function again for the check of its arguments.
            element = index.elements[0]
            if isinstance(element, VariableNode):
                return element.name
        return None

    def iter_ast_nodes(self, root):
        stack = [root]
        seen = set()
        while stack:
            node = stack.pop()
            if node is None or isinstance(node, (str, int, float, bool)):
                continue
            node_id = id(node)
            if node_id in seen:
                continue
            seen.add(node_id)
            yield node
            if isinstance(node, dict):
                values = node.values()
            elif isinstance(node, (list, tuple, set)):
                values = node
            else:
                values = getattr(node, "__dict__", {}).values()
            for value in values:
                if isinstance(value, dict):
                    stack.append(value)
                elif isinstance(value, (list, tuple, set)):
                    stack.extend(value)
                elif not isinstance(value, (str, int, float, bool)):
                    stack.append(value)

    def collect_user_function_arities(self, ast):
        arities = {}

        def record(function):
            if not isinstance(function, FunctionNode) or function.name is None:
                return
            arities.setdefault(function.name, set()).add(
                len(getattr(function, "params", []) or [])
            )

        for node in getattr(ast, "functions", []):
            if isinstance(node, FunctionNode):
                record(node)
            elif isinstance(node, StructNode):
                for method in getattr(node, "methods", []):
                    record(method)
            elif isinstance(node, ClassNode):
                for method in getattr(node, "methods", []):
                    record(method)
            elif isinstance(node, ExtensionNode):
                for method in getattr(node, "methods", []):
                    record(method)
        return arities

    def is_user_defined_function(self, func_name, arg_count=None):
        if not isinstance(func_name, str):
            return False
        if arg_count is None:
            return func_name in self.user_function_arities
        return arg_count in self.user_function_arities.get(func_name, set())

    def collect_imported_module_aliases(self, ast):
        aliases = {}
        for import_node in getattr(ast, "includes", []) or []:
            if getattr(import_node, "items", None):
                continue

            module_name = getattr(
                import_node, "module_name", getattr(import_node, "module", None)
            )
            canonical_module = self.normalize_import_module_name(module_name)
            if canonical_module is None:
                continue

            alias = getattr(import_node, "alias", None)
            if alias:
                aliases[self.map_identifier_name(alias)] = canonical_module
            else:
                aliases[self.map_identifier_name(module_name)] = canonical_module
        return aliases

    def collect_imported_function_aliases(self, imports):
        aliases = {}
        for import_node in imports:
            aliases.update(self.imported_function_aliases_from_node(import_node))
        return aliases

    def imported_function_aliases_from_node(self, import_node):
        aliases = {}
        if not getattr(import_node, "items", None):
            return aliases

        module_name = getattr(
            import_node, "module_name", getattr(import_node, "module", None)
        )
        canonical_module = self.normalize_import_module_name(module_name)
        if canonical_module is None:
            return aliases

        for item in import_node.items:
            import_name, alias = self.split_import_item_alias(item)
            if not import_name or import_name == "*":
                continue

            local_name = alias or import_name
            resolved_name = f"{canonical_module}.{import_name}"
            if resolved_name in self.function_map:
                aliases[self.map_identifier_name(local_name)] = resolved_name
        return aliases

    def normalize_import_module_name(self, module_name):
        if not isinstance(module_name, str):
            return None
        return self.IMPORT_MODULE_MAP.get(module_name)

    def split_import_item_alias(self, item):
        if not isinstance(item, str):
            return item, None

        parts = item.split(" as ", 1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()
        return item.strip(), None

    def resolve_imported_function_name(self, func_name):
        if isinstance(func_name, str):
            alias = self.imported_function_aliases.get(
                self.map_identifier_name(func_name)
            )
            if alias:
                return alias

        if not isinstance(func_name, str) or "." not in func_name:
            return func_name

        for qualifier, module_name in sorted(
            self.imported_module_aliases.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):
            prefix = f"{qualifier}."
            if func_name.startswith(prefix):
                return f"{module_name}.{func_name[len(prefix):]}"

        qualifier, member = func_name.split(".", 1)
        module_name = self.imported_module_aliases.get(qualifier)
        if not module_name:
            return func_name
        return f"{module_name}.{member}"

    def push_value_scope(self, names=None):
        scope = set()
        if names:
            scope.update(self.map_identifier_name(name) for name in names if name)
        self.scoped_value_names.append(scope)
        self.value_type_scopes.append({})

    def pop_value_scope(self):
        if self.scoped_value_names:
            self.scoped_value_names.pop()
            self.value_type_scopes.pop()

    def add_scoped_value_name(self, name):
        if name and self.scoped_value_names:
            self.scoped_value_names[-1].add(self.map_identifier_name(name))

    def is_scoped_value_name(self, name):
        name = self.map_identifier_name(name)
        return any(name in scope for scope in reversed(self.scoped_value_names))

    def generate_global_variables(self, ast):
        global_variables = getattr(ast, "global_variables", []) or []
        if not global_variables:
            return ""

        emitted = [
            variable
            for variable in global_variables
            if isinstance(variable, VariableDeclarationNode)
            and not self.is_comptime_dtype_alias(variable)
        ]
        if not emitted:
            return ""

        code = "    // Global Variables\n"
        for variable in emitted:
            code += f"    {self.generate_variable_declaration(variable)};\n"
        return code + "\n"

    def is_comptime_dtype_alias(self, variable):
        """Return True for `comptime name = DType.x` (or `alias`) declarations.

        These name a Mojo element type, not a value. Type positions already
        resolve them through ``dtype_aliases``, so they have no CrossGL value
        to declare.
        """
        if not (
            getattr(variable, "is_comptime", False)
            or getattr(variable, "is_alias", False)
        ):
            return False
        name = getattr(variable, "name", None)
        return isinstance(name, str) and name in self.dtype_aliases

    def generate_selected_gpu_kernel_global_variables(self, ast, kernel_names):
        if not kernel_names:
            return ""
        global_variables = getattr(ast, "global_variables", []) or []
        if not global_variables:
            return ""

        used_names = set()
        for function in getattr(ast, "functions", []) or []:
            if (
                isinstance(function, FunctionNode)
                and function.name in self.reachable_gpu_function_names
            ):
                used_names.update(self.collect_variable_reference_names(function))

        selected_globals = [
            variable
            for variable in global_variables
            if isinstance(variable, VariableDeclarationNode)
            and getattr(variable, "name", None) in used_names
            and (
                getattr(variable, "vtype", None)
                or self.infer_variable_declaration_type(variable) is not None
            )
        ]
        if not selected_globals:
            return ""

        code = "    // Global Variables\n"
        previous_force_typed_declarations = self.force_typed_declarations
        self.force_typed_declarations = True
        try:
            for variable in selected_globals:
                code += f"    {self.generate_variable_declaration(variable)};\n"
        finally:
            self.force_typed_declarations = previous_force_typed_declarations
        return code + "\n"

    def collect_variable_reference_names(self, root):
        names = set()
        for node in self.iter_ast_nodes(root):
            if isinstance(node, VariableNode) and isinstance(node.name, str):
                names.add(node.name)
            elif (
                isinstance(node, MemberAccessNode)
                and isinstance(node.object, VariableNode)
                and isinstance(node.object.name, str)
            ):
                names.add(node.object.name)
        return names

    def generate_struct_like_declaration(self, name, members):
        code = f"    struct {name} {{\n"
        for member in members:
            if not isinstance(member, (VariableDeclarationNode, VariableNode)):
                continue
            if getattr(member, "is_comptime", False) or getattr(
                member, "is_alias", False
            ):
                continue

            semantic = (
                self.map_attributes(member.attributes)
                if hasattr(member, "attributes")
                else ""
            )
            semantic_suffix = f" {semantic}" if semantic else ""
            member_type = self.map_type(member.vtype)
            if member.name in self.packed_argument_fields.get(name, ()):
                member_type = f"@packed {member_type}"
            code += (
                f"        {member_type} "
                f"{self.map_identifier_name(member.name)}{semantic_suffix};\n"
            )
        code += "    }\n\n"
        return code

    def generate_constant_buffer(self, cbuffer):
        attributes = self.map_attributes(getattr(cbuffer, "attributes", []))
        attributes_suffix = f" {attributes}" if attributes else ""
        code = f"    cbuffer {cbuffer.name}{attributes_suffix} {{\n"
        for member in cbuffer.members:
            member_attributes = self.map_attributes(getattr(member, "attributes", []))
            member_suffix = f" {member_attributes}" if member_attributes else ""
            code += (
                f"        {self.map_type(member.vtype)} "
                f"{self.map_identifier_name(member.name)}{member_suffix};\n"
            )
        code += "    }\n\n"
        return code

    def has_vertex_attribute(self, func):
        if not hasattr(func, "attributes") or not func.attributes:
            return False
        for attr in func.attributes:
            if hasattr(attr, "name") and attr.name in self.VERTEX_ATTRIBUTES:
                return True
        return False

    def has_fragment_attribute(self, func):
        if not hasattr(func, "attributes") or not func.attributes:
            return False
        for attr in func.attributes:
            if hasattr(attr, "name") and attr.name in self.FRAGMENT_ATTRIBUTES:
                return True
        return False

    def has_compute_attribute(self, func):
        if not hasattr(func, "attributes") or not func.attributes:
            return False
        for attr in func.attributes:
            if hasattr(attr, "name") and attr.name in self.COMPUTE_ATTRIBUTES:
                return True
        return False

    def generate_function(self, func, indent=1, stage_entry=False):
        """Render one Mojo function node as a CrossGL function.

        ``stage_entry`` marks the function a stage block holds as that stage's entry. CrossGL takes a stage's
        ``main`` as its entry, so an entry with any other name carries ``@ stage_entry``.
        """
        code = ""
        indent_str = "    " * indent
        is_selected_gpu_kernel = func.name in self.selected_gpu_kernel_names
        previous_gpu_kernel = self.current_function_is_mojo_gpu_kernel
        previous_stage_entry = self.current_function_is_stage_entry
        previous_function_name = self.current_function_name
        previous_force_typed_declarations = self.force_typed_declarations
        previous_generic_types = self.generic_type_names
        previous_non_negative = self.non_negative_locals
        self.non_negative_locals = non_negative_names(self, func)
        self.current_function_is_mojo_gpu_kernel = is_selected_gpu_kernel
        self.current_function_is_stage_entry = stage_entry and func.name != "main"
        self.current_function_name = func.name
        self.generic_type_names = (
            generic_types(func, self.structure_members)
            if self.pointer_kernel_program and not is_selected_gpu_kernel
            else {}
        )
        if is_selected_gpu_kernel:
            self.force_typed_declarations = True
        named_result = self.get_named_result_parameter(func)
        named_result_name = (
            self.map_identifier_name(named_result.name) if named_result else None
        )

        try:
            params = []
            param_names = []
            if hasattr(func, "params") and func.params:
                for p in func.params:
                    if p is named_result:
                        continue
                    if self.is_receiver_parameter(p):
                        continue
                    if not p.vtype:
                        continue
                    param_name = self.map_identifier_name(p.name)
                    param_str = f"{self.map_parameter_type(p)} {param_name}"
                    if getattr(
                        p, "is_written_receiver", False
                    ) or self.is_mutable_reference_parameter(func, p):
                        param_str = f"inout {param_str}"
                    if getattr(p, "default_value", None) is not None:
                        default_value = self.generate_expression(p.default_value)
                        param_str += f" = {default_value}"
                    if hasattr(p, "attributes") and p.attributes:
                        semantic = self.map_semantic(p.attributes)
                        if semantic:
                            param_str += f" {semantic}"
                    params.append(param_str)
                    param_names.append(param_name)

            params_str = ", ".join(params) if params else ""
            if func.return_type:
                return_type = self.map_return_type(func.return_type)
            elif named_result:
                return_type = self.map_return_type(named_result.vtype)
            else:
                return_type = "void"

            func_attributes = self.map_function_attributes(func)
            func_name = self.map_identifier_name(func.name)

            if is_selected_gpu_kernel and is_pointer_kernel(func):
                code += pointer_kernel_header(self, func, indent_str)
            else:
                type_parameters = ", ".join(
                    dict.fromkeys(self.generic_type_names.values())
                )
                if type_parameters:
                    return_type = f"generic<{type_parameters}> {return_type}"
                code += (
                    f"{indent_str}{return_type} {func_name}({params_str})"
                    f"{func_attributes} {{\n"
                )
            if named_result:
                result_type = self.map_type(named_result.vtype)
                code += f"{indent_str}    {result_type} {named_result_name};\n"

            saved_body_depth = self.function_body_depth
            self.function_body_depth = 0
            saved_loop_else_guard_stack = self.loop_else_guard_stack
            self.loop_else_guard_stack = []
            scope_names = list(param_names)
            if named_result:
                scope_names.append(named_result.name)
            self.push_value_scope(scope_names)
            for param in func.params or []:
                if param.vtype and not self.is_receiver_parameter(param):
                    self.remember_value_type(
                        param.name,
                        self.generic_type_names.get(f"type_of({param.name})")
                        or self.value_type_of(param.vtype),
                    )
            self.named_result_stack.append(named_result_name)
            try:
                if hasattr(func, "body") and func.body:
                    code += self.generate_function_body(func.body, indent + 1)
                if named_result and self.needs_named_result_fallthrough_return(
                    func.body
                ):
                    code += f"{indent_str}    return {named_result_name};\n"
            finally:
                self.named_result_stack.pop()
                self.pop_value_scope()
                self.loop_else_guard_stack = saved_loop_else_guard_stack
                self.function_body_depth = saved_body_depth
        finally:
            self.current_function_is_mojo_gpu_kernel = previous_gpu_kernel
            self.current_function_is_stage_entry = previous_stage_entry
            self.current_function_name = previous_function_name
            self.generic_type_names = previous_generic_types
            self.non_negative_locals = previous_non_negative
            self.force_typed_declarations = previous_force_typed_declarations

        code += f"{indent_str}}}\n\n"
        return code

    def get_named_result_parameter(self, func):
        if getattr(func, "return_type", None):
            return None

        candidates = [
            param
            for param in getattr(func, "params", []) or []
            if getattr(param, "parameter_convention", None) == "out"
            and getattr(param, "name", None) != "self"
            and getattr(param, "vtype", None)
        ]
        if len(candidates) != 1:
            return None
        return candidates[0]

    def is_receiver_parameter(self, param):
        return (
            getattr(param, "name", None) == "self"
            and getattr(param, "parameter_convention", None) is not None
        )

    def is_mutable_reference_parameter(self, func, param):
        """Whether ``func`` writes to its caller's variable: ``mut x: T``, or ``inout x: T`` in older Mojo.

        What a function stores through a pointer reaches the caller anyway, so a pointer is a reference only when
        the function assigns the pointer itself.
        """
        convention = getattr(param, "parameter_convention", None) or ""
        if convention.split("[")[0] not in {"mut", "inout"}:
            return False
        return pointer_type(self, param.vtype) is None or any(
            isinstance(node, AssignmentNode)
            and isinstance(node.left, VariableNode)
            and node.left.name == param.name
            for node in self.iter_ast_nodes(func.body)
        )

    def map_return_type(self, mojo_type):
        if self.is_mojo_function_type_text(mojo_type):
            return "Function"
        return self.map_type(mojo_type)

    def current_named_result(self):
        if not self.named_result_stack:
            return None
        return self.named_result_stack[-1]

    def needs_named_result_fallthrough_return(self, body):
        if not body:
            return True
        return not isinstance(body[-1], ReturnNode)

    def generate_function_body(self, body, indent=0):
        code = ""
        indent_str = "    " * indent

        self.function_body_depth += 1
        self.push_value_scope()
        try:
            for stmt in body:
                if isinstance(stmt, PassNode):
                    continue

                if isinstance(stmt, TraitNode):
                    continue
                if isinstance(stmt, ExtensionNode):
                    continue

                if isinstance(stmt, FunctionNode):
                    code += self.generate_function(stmt, indent)
                    self.add_scoped_value_name(stmt.name)
                    continue

                filled = self.generate_array_fill(stmt, indent_str)
                if filled:
                    code += filled
                    continue

                library_statements = (
                    tuple_statements(self, stmt)
                    if self.pointer_kernel_program
                    else None
                )
                if library_statements is None:
                    library_statements = self.library_statements(stmt)
                if library_statements is not None:
                    for line in library_statements:
                        code += f"{indent_str}{line};\n"
                    continue

                code += indent_str
                if isinstance(stmt, VariableDeclarationNode):
                    code += self.generate_variable_declaration(stmt) + ";\n"
                    self.add_scoped_declaration_names(stmt.name)
                    self.remember_declared_type(stmt)
                elif isinstance(stmt, VariableNode):
                    name = self.map_identifier_name(stmt.name)
                    if hasattr(stmt, "vtype") and stmt.vtype:
                        code += f"{self.map_type(stmt.vtype)} {name};\n"
                        self.remember_value_type(
                            stmt.name, self.value_type_of(stmt.vtype)
                        )
                    else:
                        code += f"{name};\n"
                    self.add_scoped_value_name(stmt.name)
                elif isinstance(stmt, AssignmentNode):
                    if self.is_implicit_assignment_declaration(stmt):
                        code += (
                            self.generate_implicit_assignment_declaration(stmt) + ";\n"
                        )
                        self.add_scoped_value_name(stmt.left.name)
                        self.remember_value_type(
                            stmt.left.name, self.declared_value_type(stmt.right)
                        )
                    else:
                        code += self.generate_assignment(stmt) + ";\n"
                elif isinstance(stmt, ReturnNode):
                    if stmt.value is None or self.is_none_literal(stmt.value):
                        named_result = self.current_named_result()
                        if named_result:
                            code += f"return {named_result};\n"
                        else:
                            code += "return;\n"
                    else:
                        code += f"return {self.generate_expression(stmt.value)};\n"
                elif isinstance(stmt, BreakNode):
                    loop_else_guard = self.current_loop_else_guard()
                    if loop_else_guard:
                        code += f"{loop_else_guard} = false;\n"
                        code += f"{indent_str}break;\n"
                    else:
                        code += "break;\n"
                elif isinstance(stmt, ContinueNode):
                    code += "continue;\n"
                elif isinstance(stmt, BinaryOpNode):
                    code += f"{self.generate_expression(stmt)};\n"
                elif isinstance(stmt, ForNode):
                    code += self.generate_for_loop(stmt, indent)
                elif isinstance(stmt, RangeForNode):
                    code += self.generate_range_for_loop(stmt, indent)
                elif isinstance(stmt, WhileNode):
                    code += self.generate_while_loop(stmt, indent)
                elif isinstance(stmt, WithNode):
                    code += self.generate_with_block(stmt, indent)
                elif isinstance(stmt, TryExceptNode):
                    code += self.generate_try_except_block(stmt, indent)
                elif isinstance(stmt, ImportNode):
                    code += f"{self.generate_import_comment(stmt)}\n"
                elif isinstance(stmt, IfNode):
                    code += self.generate_if_statement(stmt, indent)
                elif isinstance(stmt, SwitchNode):
                    code += self.generate_switch_statement(stmt, indent)
                elif isinstance(
                    stmt,
                    (FunctionCallNode, MethodCallNode, CallNode, VectorConstructorNode),
                ):
                    code += f"{self.generate_expression(stmt)};\n"
                elif isinstance(stmt, str):
                    code += f"{stmt};\n"
                else:
                    # For any unhandled statement type
                    code += f"// Unhandled statement type: {type(stmt).__name__}\n"
        finally:
            self.pop_value_scope()
            self.function_body_depth -= 1

        return code

    def generate_array_fill(self, stmt, indent_str):
        """The CrossGL statements of a declaration or assignment whose array a loop fills, else ``""``."""
        if isinstance(stmt, VariableDeclarationNode):
            value, target = getattr(stmt, "initial_value", None), stmt.name
        elif isinstance(stmt, AssignmentNode) and stmt.operator == "=":
            value, target = stmt.right, stmt.left
        else:
            return ""
        if not is_array_constructor(value) or isinstance(target, TupleNode):
            return ""
        declared = isinstance(stmt, VariableDeclarationNode) or (
            self.is_implicit_assignment_declaration(stmt)
        )
        name = getattr(target, "name", target)
        text = (
            self.map_identifier_name(name)
            if declared
            else self.generate_expression(target)
        )
        filled = array_fill_statements(self, text, value, indent_str, declared)
        if not filled or not declared:
            return filled
        declaration = array_declaration(self, text, value)
        self.add_scoped_value_name(name)
        self.remember_value_type(name, self.expression_type(value))
        return f"{indent_str}{declaration};\n{filled}"

    def is_implicit_assignment_declaration(self, node):
        if self.function_body_depth != 1:
            return False
        if getattr(node, "operator", "=") != "=":
            return False
        if not isinstance(node.left, VariableNode):
            return False
        if getattr(node.left, "vtype", ""):
            return False
        return node.left.name != "_" and not self.is_scoped_value_name(node.left.name)

    def is_none_literal(self, node):
        return (
            isinstance(node, VariableNode)
            and node.name == "None"
            and not getattr(node, "vtype", "")
        )

    def generate_implicit_assignment_declaration(self, node):
        array = array_declaration(
            self, self.map_identifier_name(node.left.name), node.right
        )
        if array is not None:
            return array
        value = self.generate_expression(node.right)
        return f"var {self.map_identifier_name(node.left.name)} = {value}"

    def generate_import_comment(self, node):
        if getattr(node, "items", None):
            items = ", ".join(node.items)
            return f"// from {node.module_name} import {items}"
        comment = f"// import {node.module_name}"
        if node.alias:
            comment += f" as {node.alias}"
        return comment

    def generate_variable_declaration(self, node):
        attributes = self.map_attributes(getattr(node, "attributes", []))
        has_initial_value = (
            hasattr(node, "initial_value") and node.initial_value is not None
        )

        name = self.generate_declaration_name(node.name)
        if has_initial_value:
            allocation = stack_allocation_declaration(self, name, node.initial_value)
            if allocation is not None:
                return allocation
            array = (
                array_declaration(self, name, node.initial_value)
                if self.pointer_kernel_program
                else None
            )
            if array is not None:
                if getattr(node, "is_comptime", False):
                    return f"const {array}"
                return array
            inferred = self.typed_declaration(name, node)
            if inferred is not None:
                return inferred
        inferred_type = (
            self.infer_variable_declaration_type(node)
            if self.force_typed_declarations and not node.vtype
            else None
        )
        declaration_type = None
        if node.vtype or inferred_type:
            declaration_type = (
                self.map_type(node.vtype) if node.vtype else inferred_type
            )
            declaration = f"{declaration_type} {name}"
        else:
            var_type = "var" if node.var_type == "var" else "let"
            declaration = f"{var_type} {name}"

        if attributes and not has_initial_value:
            declaration += f" {attributes}"

        if has_initial_value:
            value = self.generate_expression(node.initial_value)
            if isinstance(node.initial_value, ListLiteralNode) and is_array_type_text(
                declaration_type
            ):
                # A list literal initializes a Mojo array as a braced list does a CrossGL one.
                value = "{" + value[1:-1] + "}"
            declaration += f" = {value}"
            if attributes:
                declaration = f"{attributes} {declaration}"
        if getattr(node, "is_comptime", False) and (node.vtype or inferred_type):
            # A comptime value is a constant of the program.
            declaration = f"const {declaration}"
        return declaration

    def typed_declaration(self, name, node):
        """``var name = value`` with the type of an array or a pointer, which CrossGL has to name, else ``None``."""
        if (
            node.vtype
            or getattr(node, "attributes", None)
            or not self.pointer_kernel_program
        ):
            return None
        value = node.initial_value
        kind = self.expression_type(value)
        if is_array_type_text(kind):
            declaration = f"{kind} {name} = {self.generate_expression(value)}"
            constant = getattr(node, "is_comptime", False)
            return f"const {declaration}" if constant else declaration
        if pointer_element(kind) is None:
            return None
        memory = pointed_memory(self, value)
        address = f"(&{memory[0]})" if memory else self.generate_expression(value)
        return f"{kind} {name} = {address}"

    def infer_variable_declaration_type(self, node):
        value = getattr(node, "initial_value", getattr(node, "value", None))
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        if isinstance(value, float):
            return "float"
        if isinstance(value, str):
            normalized = self.normalize_numeric_literal(value)
            if self.is_integer_literal(normalized):
                return "int"
            if self.is_numeric_literal(normalized):
                return "float"
        if isinstance(value, UnaryOpNode) and value.op in {"-", "+"}:
            operand = getattr(value, "operand", None)
            if isinstance(operand, str):
                normalized = self.normalize_numeric_literal(operand)
                if self.is_integer_literal(normalized):
                    return "int"
                if self.is_numeric_literal(normalized):
                    return "float"
        if (
            self.current_function_is_mojo_gpu_kernel
            and isinstance(value, BinaryOpNode)
            and self.expression_uses_mojo_gpu_builtins(value)
        ):
            # std.gpu's block_idx, thread_idx, block_dim and global_idx fields are UInt, and so is arithmetic on
            # them and integer literals alone.
            if self.is_mojo_gpu_index_arithmetic(value):
                return "uint"
            return "int"
        if getattr(node, "is_comptime", False):
            return self.declared_value_type(value)
        return None

    def is_mojo_gpu_index_arithmetic(self, node):
        """Whether ``node`` is ``+``, ``-``, ``*``, ``//`` and ``%`` of std.gpu index fields and integer literals."""
        if isinstance(node, BinaryOpNode):
            return node.op in {"+", "-", "*", "//", "%"} and all(
                self.is_mojo_gpu_index_arithmetic(side)
                for side in (node.left, node.right)
            )
        if isinstance(node, MemberAccessNode):
            return (
                isinstance(node.object, VariableNode)
                and node.object.name in self.MOJO_GPU_BUILTIN_MAP
                and node.member in {"x", "y", "z"}
            )
        return self.is_integer_literal(node)

    def is_integer_literal(self, value):
        if isinstance(value, int) and not isinstance(value, bool):
            return True
        if not isinstance(value, str):
            return False
        normalized = value.strip()
        if normalized.startswith(("-", "+")):
            normalized = normalized[1:]
        return bool(
            re.match(
                r"^(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*)$",
                normalized,
            )
        )

    def expression_uses_mojo_gpu_builtins(self, node):
        for child in self.iter_ast_nodes(node):
            if (
                isinstance(child, VariableNode)
                and child.name in self.MOJO_GPU_BUILTIN_MAP
            ):
                return True
            if (
                isinstance(child, MemberAccessNode)
                and isinstance(child.object, VariableNode)
                and child.object.name in self.MOJO_GPU_BUILTIN_MAP
            ):
                return True
        return False

    def generate_declaration_name(self, name):
        if isinstance(name, TupleNode):
            return self.generate_expression(name)
        return self.normalize_type_expression_operators(self.map_identifier_name(name))

    def add_scoped_declaration_names(self, name):
        if isinstance(name, TupleNode):
            for element in name.elements:
                if isinstance(element, VariableNode):
                    self.add_scoped_value_name(element.name)
            return
        self.add_scoped_value_name(name)

    def generate_assignment(self, node):
        divided = floor_division_assignment(self, node)
        if divided is not None:
            return divided
        operated = item_assignment(self, node) or operator_assignment(self, node)
        if operated is not None:
            return operated
        left = self.generate_expression(node.left)
        right = self.generate_expression(node.right)
        op = self.map_operator(node.operator if hasattr(node, "operator") else "=")
        return f"{left} {op} {right}"

    def generate_nested_expression(self, expr):
        rendered = self.generate_expression(expr)
        if isinstance(expr, AssignmentNode):
            return f"({rendered})"
        return rendered

    def generate_for_loop(self, node, indent):
        indent_str = "    " * indent
        init = self.generate_for_initializer(node.init) if node.init else ""
        condition = (
            self.generate_expression(node.condition) if node.condition else "true"
        )
        update = self.generate_expression(node.update) if node.update else ""
        else_body = getattr(node, "else_body", []) or []
        loop_else_guard = self.begin_loop_else_guard(else_body)

        code = self.generate_loop_else_guard_declaration(loop_else_guard, indent)
        code += f"for ({init}; {condition}; {update}) {{\n"
        try:
            if hasattr(node, "body") and node.body:
                code += self.generate_function_body(node.body, indent + 1)
        finally:
            self.end_loop_else_guard(loop_else_guard)
        code += indent_str + "}\n"
        code += self.generate_loop_else_block(loop_else_guard, else_body, indent)
        return code

    def generate_with_block(self, node, indent):
        indent_str = "    " * indent
        contexts = getattr(node, "contexts", None) or [(node.context_expr, node.alias)]
        context_items = []
        for context_expr, alias in contexts:
            context = self.generate_expression(context_expr)
            if alias:
                context += f" as {alias}"
            context_items.append(context)
        code = f"{{ // with {', '.join(context_items)}\n"
        if getattr(node, "body", None):
            code += self.generate_function_body(node.body, indent + 1)
        code += indent_str + "}\n"
        return code

    def generate_try_except_block(self, node, indent):
        indent_str = "    " * indent
        code = "try {\n"
        if getattr(node, "try_body", None):
            code += self.generate_function_body(node.try_body, indent + 1)
        code += indent_str + "}"
        if getattr(node, "except_body", None):
            exception_name = f" ({node.exception_name})" if node.exception_name else ""
            code += f" catch{exception_name} {{\n"
            code += self.generate_function_body(node.except_body, indent + 1)
            code += indent_str + "}"
        if getattr(node, "else_body", None):
            code += " else {\n"
            code += self.generate_function_body(node.else_body, indent + 1)
            code += indent_str + "}"
        if getattr(node, "finally_body", None):
            code += " finally {\n"
            code += self.generate_function_body(node.finally_body, indent + 1)
            code += indent_str + "}"
        code += "\n"
        return code

    def generate_for_initializer(self, node):
        if isinstance(node, VariableDeclarationNode):
            name = self.generate_declaration_name(node.name)
            if node.vtype:
                declaration = f"{self.map_type(node.vtype)} {name}"
            else:
                declaration = f"{node.var_type} {name}"
            if getattr(node, "initial_value", None) is not None:
                value = self.generate_expression(node.initial_value)
                declaration += f" = {value}"
            return declaration
        return self.generate_expression(node)

    def generate_range_for_loop(self, node, indent):
        indent_str = "    " * indent
        target = self.generate_declaration_name(node.name)
        else_body = getattr(node, "else_body", []) or []
        loop_else_guard = self.begin_loop_else_guard(else_body)

        if isinstance(node.name, str) and self.is_range_call(node.iterable):
            code = self.generate_loop_else_guard_declaration(loop_else_guard, indent)
            code += self.generate_range_call_for_loop(node)
        elif (loop := array_loop_header(self, node)) is not None:
            code = self.generate_loop_else_guard_declaration(loop_else_guard, indent)
            code += f"{loop[0]}{indent_str}    {loop[1]}"
        else:
            loop = None
            iterable = self.generate_expression(node.iterable)
            code = self.generate_loop_else_guard_declaration(loop_else_guard, indent)
            code += f"for {target} in {iterable} {{\n"

        self.push_value_scope([node.name] if isinstance(node.name, str) else None)
        if isinstance(node.name, str) and self.is_range_call(node.iterable):
            self.remember_value_type(node.name, "int")
        elif loop is not None:
            self.remember_value_type(node.name, loop[2])
        try:
            if hasattr(node, "body") and node.body:
                code += self.generate_function_body(node.body, indent + 1)
        finally:
            self.pop_value_scope()
            self.end_loop_else_guard(loop_else_guard)
        code += indent_str + "}\n"
        code += self.generate_loop_else_block(loop_else_guard, else_body, indent)
        return code

    def is_range_call(self, node):
        return isinstance(node, FunctionCallNode) and node.name == "range"

    def generate_range_call_for_loop(self, node):
        args = getattr(node.iterable, "args", [])
        if len(args) == 1:
            start = "0"
            stop = self.generate_expression(args[0])
            step = "1"
        elif len(args) == 2:
            start = self.generate_expression(args[0])
            stop = self.generate_expression(args[1])
            step = "1"
        elif len(args) == 3:
            start = self.generate_expression(args[0])
            stop = self.generate_expression(args[1])
            step = self.generate_expression(args[2])
        else:
            iterable = self.generate_expression(node.iterable)
            target = self.generate_declaration_name(node.name)
            return f"for {target} in {iterable} {{\n"

        condition = self.generate_range_condition(node.name, stop, args, step)
        target = self.map_identifier_name(node.name)
        update = f"{target}++" if step == "1" else f"{target} += {step}"
        return f"for (int {target} = {start}; {condition}; {update}) {{\n"

    def generate_range_condition(self, name, stop, args, generated_step):
        name = self.map_identifier_name(name)
        if self.is_negative_range_step(args, generated_step):
            return f"{name} > {stop}"
        if self.has_dynamic_range_step(args, generated_step):
            return (
                f"(({generated_step} > 0) ? " f"({name} < {stop}) : ({name} > {stop}))"
            )
        return f"{name} < {stop}"

    def has_dynamic_range_step(self, args, generated_step):
        return len(args) == 3 and not self.is_numeric_range_step(args, generated_step)

    def is_negative_range_step(self, args, generated_step):
        if len(args) != 3:
            return False

        step = args[2]
        if isinstance(step, UnaryOpNode) and step.op == "-":
            return self.is_numeric_literal(step.operand)
        return self.is_negative_numeric_literal(generated_step)

    def is_numeric_range_step(self, args, generated_step):
        if len(args) != 3:
            return True

        step = args[2]
        if isinstance(step, UnaryOpNode) and step.op == "-":
            return self.is_numeric_literal(step.operand)
        return self.is_numeric_literal(
            generated_step
        ) or self.is_negative_numeric_literal(generated_step)

    def is_numeric_literal(self, value):
        if isinstance(value, (int, float)):
            return True
        if not isinstance(value, str):
            return False
        return bool(self.NUMERIC_LITERAL_PATTERN.match(value))

    def normalize_numeric_literal(self, value):
        return value.replace("_", "")

    def is_negative_numeric_literal(self, value):
        if isinstance(value, (int, float)):
            return value < 0
        if not isinstance(value, str):
            return False
        normalized = value.strip()
        if normalized.startswith("(") and normalized.endswith(")"):
            normalized = normalized[1:-1].strip()
        if not normalized.startswith("-"):
            return False
        return self.is_numeric_literal(normalized[1:])

    def generate_while_loop(self, node, indent):
        indent_str = "    " * indent
        condition = (
            self.generate_expression(node.condition) if node.condition else "true"
        )
        else_body = getattr(node, "else_body", []) or []
        loop_else_guard = self.begin_loop_else_guard(else_body)

        code = self.generate_loop_else_guard_declaration(loop_else_guard, indent)
        code += f"while ({condition}) {{\n"
        try:
            if hasattr(node, "body") and node.body:
                code += self.generate_function_body(node.body, indent + 1)
        finally:
            self.end_loop_else_guard(loop_else_guard)
        code += indent_str + "}\n"
        code += self.generate_loop_else_block(loop_else_guard, else_body, indent)
        return code

    def begin_loop_else_guard(self, else_body):
        guard = None
        if else_body:
            guard = f"__mojo_loop_completed_{self.loop_else_guard_counter}"
            self.loop_else_guard_counter += 1
        self.loop_else_guard_stack.append(guard)
        return guard

    def end_loop_else_guard(self, guard):
        self.loop_else_guard_stack.pop()

    def current_loop_else_guard(self):
        if not self.loop_else_guard_stack:
            return None
        return self.loop_else_guard_stack[-1]

    def generate_loop_else_guard_declaration(self, guard, indent):
        if guard is None:
            return ""
        return f"bool {guard} = true;\n{'    ' * indent}"

    def generate_loop_else_block(self, guard, else_body, indent):
        if guard is None:
            return ""

        indent_str = "    " * indent
        code = f"{indent_str}if ({guard}) {{\n"
        code += self.generate_function_body(else_body, indent + 1)
        code += indent_str + "}\n"
        return code

    def generate_if_statement(self, node, indent):
        indent_str = "    " * indent
        condition = self.generate_expression(node.condition)

        code = f"if ({condition}) {{\n"
        if hasattr(node, "if_body") and node.if_body:
            code += self.generate_function_body(node.if_body, indent + 1)
        code += indent_str + "}"

        if hasattr(node, "else_body") and node.else_body:
            if isinstance(node.else_body, list):
                if len(node.else_body) == 1 and isinstance(node.else_body[0], IfNode):
                    code += " else "
                    code += self.generate_if_statement(node.else_body[0], indent)
                else:
                    code += " else {\n"
                    code += self.generate_function_body(node.else_body, indent + 1)
                    code += indent_str + "}"
            elif isinstance(node.else_body, IfNode):
                code += " else "
                code += self.generate_if_statement(node.else_body, indent)
            else:
                code += " else {\n"
                code += self.generate_function_body([node.else_body], indent + 1)
                code += indent_str + "}"

        code += "\n"
        return code

    def generate_switch_statement(self, node, indent):
        indent_str = "    " * indent
        expression = self.generate_expression(node.expression)

        code = f"switch ({expression}) {{\n"

        self.loop_else_guard_stack.append(None)
        try:
            if hasattr(node, "cases") and node.cases:
                for case in node.cases:
                    if hasattr(case, "condition") and case.condition is not None:
                        case_value = self.generate_expression(case.condition)
                        code += indent_str + f"    case {case_value}:\n"
                    else:
                        code += indent_str + "    default:\n"

                    if hasattr(case, "body") and case.body:
                        code += self.generate_function_body(case.body, indent + 2)
        finally:
            self.loop_else_guard_stack.pop()

        code += indent_str + "}\n"
        return code

    def generate_expression(self, expr):
        """Render a Mojo backend expression node as CrossGL syntax."""
        if expr is None:
            return ""
        elif isinstance(expr, str):
            if self.is_numeric_literal(expr):
                return self.normalize_numeric_literal(expr)
            if self.is_mojo_function_type_text(expr):
                return self.normalize_type_expression_operators(expr)
            literal = self.normalize_string_literal(expr)
            if literal != expr or self.split_string_literal(expr) is not None:
                return literal
            return self.normalize_type_expression_operators(expr)
        elif isinstance(expr, (int, float, bool)):
            return str(expr)
        elif isinstance(expr, VariableNode):
            library = self.library_value(expr)
            if library is not None:
                return library[0]
            name = self.map_mojo_gpu_builtin_name(expr.name)
            if hasattr(expr, "vtype") and expr.vtype:
                return f"{self.map_type(expr.vtype)} {name}"
            else:
                return name
        elif isinstance(expr, VariableDeclarationNode):
            return self.generate_variable_declaration(expr)
        elif isinstance(expr, TupleNode):
            return crossgl_tuple_literal(
                self.generate_expression(e) for e in expr.elements
            )
        elif isinstance(expr, ListLiteralNode):
            elements = ", ".join(self.generate_expression(e) for e in expr.elements)
            return f"[{elements}]"
        elif isinstance(expr, ListComprehensionNode):
            return self.generate_list_comprehension(expr)
        elif isinstance(expr, DictLiteralNode):
            return self.generate_dict_literal(expr)
        elif isinstance(expr, BracedLiteralNode):
            elements = ", ".join(
                self.generate_expression(element) for element in expr.elements
            )
            return f"{{{elements}}}"
        elif isinstance(expr, SetComprehensionNode):
            return self.generate_set_comprehension(expr)
        elif isinstance(expr, DictComprehensionNode):
            return self.generate_dict_comprehension(expr)
        elif isinstance(expr, SliceNode):
            return self.generate_slice_index(expr)
        elif isinstance(expr, SpreadExpressionNode):
            return self.generate_expression(expr.expression)
        elif isinstance(expr, AssignmentNode):
            return self.generate_assignment(expr)
        elif isinstance(expr, BinaryOpNode):
            operated = operator_call(self, expr)
            if operated is not None:
                return operated
            divided = floor_division(self, expr)
            if divided is not None:
                return divided
            comparison = whole_vector_comparison(self, expr)
            if comparison is not None:
                return comparison
            left = self.generate_nested_expression(expr.left)
            right = self.generate_nested_expression(expr.right)
            op = expr.op if hasattr(expr, "op") else "+"
            if op == "in":
                return f"contains({right}, {left})"
            if op == "not in":
                return f"(!contains({right}, {left}))"
            op = self.map_operator(op)
            return wrapped_narrow_result(self, expr, f"({left} {op} {right})")
        elif isinstance(expr, UnaryOpNode):
            operated = operator_call(self, expr)
            if operated is not None:
                return operated
            inverted = bool_vector_not(self, expr)
            if inverted is not None:
                return inverted
            operand = self.generate_nested_expression(expr.operand)
            op = expr.op if hasattr(expr, "op") else "+"
            if op == "await":
                return operand
            return wrapped_narrow_result(self, expr, f"({op}{operand})")
        elif isinstance(expr, CastNode):
            target_type = self.map_type(expr.target_type)
            value = self.generate_expression(expr.expression)
            return f"{target_type}({value})"
        elif (library := self.library_call_text(expr)) is not None:
            return library
        elif isinstance(expr, FunctionCallNode):
            if self.pointer_kernel_program:
                structure = constructed_structure(self, expr)
                if structure is not None:
                    return structure[0]()
            args = []
            if hasattr(expr, "args") and expr.args:
                args = [self.generate_expression(arg) for arg in expr.args]
            args_str = ", ".join(args)
            func_name = self.map_function(expr.name, len(args))
            return f"{func_name}({args_str})"
        elif isinstance(expr, MethodCallNode):
            if self.structure_methods:
                own = method_call(self, expr)
                if own is not None:
                    return own[0]()
            args = []
            if hasattr(expr, "args") and expr.args:
                args = [self.generate_expression(arg) for arg in expr.args]
            args_str = ", ".join(args)
            if expr.method == "splat":
                simd_type = self.map_simd_type_expression(expr.object)
                if simd_type and len(args) == 1:
                    return f"{simd_type}({args_str})"

            obj = self.generate_member_receiver_expression(expr.object)
            method_name = self.map_member_name(expr.method)
            full_name = f"{obj}.{method_name}"
            if self.is_scoped_value_name(obj):
                if self.pointer_kernel_program:
                    # A method of a local value (a structure's own method, SIMD.cast) has no CrossGL form here.
                    return pointer_kernel_method_call(self, obj, method_name, args)
                return f"{obj}.{method_name}({args_str})"
            func_name = self.map_function(full_name, len(args))
            if func_name != full_name:
                return f"{func_name}({args_str})"
            if self.pointer_kernel_program:
                return pointer_kernel_method_call(self, obj, method_name, args)
            return f"{obj}.{method_name}({args_str})"
        elif isinstance(expr, CallNode):
            if self.is_mlir_op_specialization_call(expr):
                return self.generate_mlir_op_specialization_call(expr)
            callee = self.generate_expression(expr.callee)
            args = []
            if hasattr(expr, "args") and expr.args:
                args = [self.generate_expression(arg) for arg in expr.args]
            if self.is_indirect_call_callee(expr.callee):
                call_args = [callee] + args
                return f"__mojo_indirect_call({', '.join(call_args)})"
            args_str = ", ".join(args)
            if self.pointer_kernel_program and "[" in callee:
                return refuse_parametric_call(self, callee)
            return f"{callee}({args_str})"
        elif isinstance(expr, MemberAccessNode):
            library = self.library_value(expr)
            if library is not None:
                return library[0]
            obj = self.generate_member_receiver_expression(expr.object)
            return f"{obj}.{self.map_member_name(expr.member)}"
        elif isinstance(expr, TernaryOpNode):
            condition = self.generate_nested_expression(expr.condition)
            true_expr = self.generate_nested_expression(expr.true_expr)
            false_expr = self.generate_nested_expression(expr.false_expr)
            return f"({condition} ? {true_expr} : {false_expr})"
        elif isinstance(expr, VectorConstructorNode):
            array = array_value(self, expr)
            if array is not None:
                return array
            args = []
            if hasattr(expr, "args") and expr.args:
                args = [self.generate_expression(arg) for arg in expr.args]
            args_str = ", ".join(args)
            type_name = self.map_type(expr.type_name)
            if self.pointer_kernel_program and "[" in str(type_name):
                # A parameterized Mojo type or function the importer does not map reaches CrossGL as Mojo text.
                return refuse_parametric_call(self, type_name)
            return f"{type_name}({args_str})"
        elif isinstance(expr, ArrayAccessNode):
            chosen = self.library_tuple_element(expr)
            if chosen is not None:
                return chosen
            if self.should_elide_empty_postfix_access(expr):
                return self.generate_expression(expr.array)
            if self.is_empty_array_access(expr):
                memory = pointed_memory(self, expr.array)
                if memory is not None:
                    return memory[0]
                # ``p[]`` calls ``__getitem__()`` with no index: a pointer dereference, or another type's own
                # operation. The importer does not know which, and writing ``p`` would copy the pointer.
                return self.refuse_import(
                    f"the empty subscript '{self.generate_expression(expr.array)}[]' has no CrossGL form: "
                    "the importer cannot tell a pointer dereference from another type's __getitem__()",
                    placeholder="0",
                )
            if self.is_mlir_type_literal_access(expr):
                return self.generate_mlir_type_literal_expression(expr)
            operated = operator_call(self, expr)
            if operated is not None:
                return operated
            array = self.generate_expression(expr.array)
            index = self.generate_array_index(expr.index)
            return f"{array}[{index}]"
        else:
            return self.refuse_import(
                f"the Mojo expression {type(expr).__name__} has no CrossGL form in the importer",
                placeholder="0",
            )

    def generate_array_index(self, index):
        if isinstance(index, AssignmentNode) and isinstance(index.left, VariableNode):
            return self.generate_array_index(index.right)
        if isinstance(index, SliceNode):
            return self.generate_slice_index(index)
        if isinstance(index, TupleNode):
            return ", ".join(
                self.generate_expression(element) for element in index.elements
            )
        return self.generate_expression(index)

    def is_indirect_call_callee(self, callee):
        return isinstance(callee, FunctionCallNode)

    def is_mlir_type_literal_access(self, expr):
        return isinstance(expr.array, VariableNode) and expr.array.name in {
            "__mlir_type",
            "__mlir_attr",
        }

    def is_mlir_op_specialization_call(self, expr):
        return isinstance(
            expr.callee, ArrayAccessNode
        ) and self.is_mlir_op_member_access(expr.callee.array)

    def is_mlir_op_member_access(self, expr):
        return (
            isinstance(expr, MemberAccessNode)
            and isinstance(expr.object, VariableNode)
            and expr.object.name == "__mlir_op"
        )

    def generate_mlir_op_specialization_call(self, expr):
        callee = expr.callee
        op_name = self.map_identifier_name(callee.array.member)
        payload = self.render_mlir_literal_payload(callee.index)
        payload_name = self.sanitize_identifier(payload)
        func_name = f"MLIR_Op_{op_name}_{payload_name}"
        args = [self.generate_expression(arg) for arg in getattr(expr, "args", [])]
        return f"{func_name}({', '.join(args)})"

    def should_elide_empty_postfix_access(self, expr):
        """``Type[]`` names ``Type`` with its default parameters, so the brackets can go; a value's ``[]`` cannot."""
        if not self.is_empty_array_access(expr):
            return False

        array = expr.array
        if isinstance(array, VariableNode) and array.name:
            return array.name[0].isupper()
        return False

    def generate_mlir_type_literal_expression(self, expr):
        payload = self.render_mlir_literal_payload(expr.index)
        if expr.array.name == "__mlir_attr":
            return f"MLIRAttr_{self.sanitize_identifier(payload)}"
        return self.map_mlir_type_payload(payload)

    def render_mlir_literal_payload(self, node):
        if isinstance(node, TupleNode):
            return "_".join(
                part
                for part in (self.render_mlir_literal_payload(e) for e in node.elements)
                if part
            )
        if isinstance(node, UnaryOpNode) and node.op == "+":
            return self.render_mlir_literal_payload(node.operand)
        if isinstance(node, VariableNode):
            payload = self.unquote_backtick_identifier(node.name)
            if payload is not None:
                return payload
            return self.map_identifier_name(node.name)
        if isinstance(node, str):
            literal_parts = self.split_string_literal(node)
            if literal_parts is not None:
                return literal_parts[2]
            return node
        return self.generate_expression(node)

    def generate_member_receiver_expression(self, expr):
        if self.is_empty_array_access(expr):
            return self.generate_expression(expr.array)
        return self.generate_expression(expr)

    def is_empty_array_access(self, expr):
        return (
            isinstance(expr, ArrayAccessNode)
            and isinstance(expr.index, TupleNode)
            and not expr.index.elements
        )

    def map_simd_type_expression(self, node):
        if not isinstance(node, ArrayAccessNode):
            return None
        if not isinstance(node.array, VariableNode) or node.array.name != "SIMD":
            return None

        if isinstance(node.index, TupleNode):
            elements = node.index.elements
        else:
            elements = [node.index]
        if len(elements) != 2:
            return None

        dtype = self.generate_expression(elements[0])
        width = self.generate_expression(elements[1])
        simd_type = f"SIMD[{dtype}, {width}]"
        mapped_type = self.map_type(simd_type)
        if mapped_type == simd_type:
            return None
        return mapped_type

    def generate_list_comprehension(self, expr):
        pieces = [self.generate_expression(expr.expression)]
        pieces.extend(self.generate_comprehension_clauses(expr.clauses))
        return f"[{' '.join(pieces)}]"

    def generate_set_comprehension(self, expr):
        pieces = [self.generate_expression(expr.expression)]
        pieces.extend(self.generate_comprehension_clauses(expr.clauses))
        return f"{{{' '.join(pieces)}}}"

    def generate_dict_literal(self, expr):
        entries = [
            f"{self.generate_expression(key)}: {self.generate_expression(value)}"
            for key, value in expr.entries
        ]
        return f"{{{', '.join(entries)}}}"

    def generate_dict_comprehension(self, expr):
        key = self.generate_expression(expr.key)
        value = self.generate_expression(expr.value)
        pieces = [f"{key}: {value}"]
        pieces.extend(self.generate_comprehension_clauses(expr.clauses))
        return f"{{{' '.join(pieces)}}}"

    def generate_comprehension_clauses(self, clauses):
        pieces = []
        for clause in clauses:
            if clause["kind"] == "for":
                pattern = self.generate_comprehension_pattern(clause["pattern"])
                iterable = self.generate_expression(clause["iterable"])
                pieces.append(f"for {pattern} in {iterable}")
            elif clause["kind"] == "if":
                condition = self.generate_expression(clause["condition"])
                pieces.append(f"if {condition}")
        return pieces

    def generate_comprehension_pattern(self, pattern):
        if isinstance(pattern, TupleNode):
            return ", ".join(
                self.generate_expression(element) for element in pattern.elements
            )
        return self.generate_expression(pattern)

    def generate_slice_index(self, index):
        """Refuse a slice: CrossGL has no slice values, and ``a[i:]`` is not a CrossGL index."""
        return self.refuse_import(
            f"the slice '{self.render_slice_text(index)}' has no CrossGL form: CrossGL has no slice values",
            placeholder="0",
        )

    def render_slice_text(self, index):
        start = self.generate_expression(index.start) if index.start is not None else ""
        stop = self.generate_expression(index.stop) if index.stop is not None else ""
        if index.has_step:
            step = (
                self.generate_expression(index.step) if index.step is not None else ""
            )
            return f"{start}:{stop}:{step}"
        return f"{start}:{stop}"

    def map_parameter_type(self, parameter):
        """The CrossGL type of a function's ``parameter``, whose unbound ``SIMD`` type is its own type parameter."""
        generic = self.generic_type_names.get(f"type_of({parameter.name})")
        if generic is not None:
            return generic
        return self.map_type(parameter.vtype)

    def map_type(self, mojo_type):
        """Map a Mojo type name to the closest CrossGL type name."""
        if mojo_type is None:
            return "void"
        if isinstance(mojo_type, str) and mojo_type.strip() in self.generic_type_names:
            return self.generic_type_names[mojo_type.strip()]
        if isinstance(mojo_type, str) and self.has_malformed_type_dots(mojo_type):
            return self.refuse_import(
                f"malformed Mojo type '{mojo_type}': '..' is not a valid Mojo type argument",
                placeholder="int",
            )
        if isinstance(mojo_type, str) and mojo_type.startswith("*"):
            mojo_type = mojo_type[1:].lstrip()
        mojo_type = self.strip_reference_type(mojo_type)
        mojo_type = self.normalize_mojo_function_type_text(mojo_type)
        gpu_resource_type = self.map_mojo_gpu_resource_type(mojo_type)
        if gpu_resource_type:
            return gpu_resource_type
        mapped_type = self.type_map.get(mojo_type)
        if mapped_type:
            return mapped_type
        scalar = _SCALAR.match(str(mojo_type).strip())
        if scalar and scalar[1] in self.MOJO_DTYPE_TYPE_MAP:
            return self.MOJO_DTYPE_TYPE_MAP[scalar[1]]
        pointer = pointer_type(self, mojo_type) if self.pointer_kernel_program else None
        if pointer:
            return pointer
        array_type = mojo_array_type(self, mojo_type)
        if array_type:
            return array_type
        mlir_type = self.map_mlir_backtick_type(mojo_type)
        if mlir_type:
            return mlir_type
        matrix_type = self.map_matrix_type(mojo_type)
        if matrix_type:
            return matrix_type
        return self.normalize_type_expression_operators(mojo_type)

    def has_malformed_type_dots(self, text):
        quote = None
        index = 0
        while index < len(text):
            char = text[index]
            if quote:
                if char == "\\":
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char == ".":
                run_end = index + 1
                while run_end < len(text) and text[run_end] == ".":
                    run_end += 1
                run_length = run_end - index
                if run_length not in {1, 3}:
                    return True
                index = run_end
                continue
            index += 1
        return False

    def map_mojo_gpu_builtin_name(self, name):
        if (
            self.current_function_is_mojo_gpu_kernel
            or self.current_function_name in self.reachable_gpu_function_names
        ):
            return self.MOJO_GPU_BUILTIN_MAP.get(name, self.map_identifier_name(name))
        return self.map_identifier_name(name)

    def map_mojo_gpu_resource_type(self, mojo_type):
        if not (
            self.current_function_is_mojo_gpu_kernel
            and isinstance(mojo_type, str)
            and mojo_type.startswith("TileTensor[")
            and mojo_type.endswith("]")
        ):
            return None

        payload = mojo_type[len("TileTensor[") : -1]
        parts = self.split_top_level_comma_list(payload)
        if not parts:
            return None
        dtype = self.resolve_mojo_dtype_type(parts[0])
        if dtype is None:
            return None
        return f"RWStructuredBuffer<{dtype}>"

    def resolve_mojo_dtype_type(self, dtype_expr):
        dtype_expr = dtype_expr.strip()
        # ``dtype_aliases`` holds the program's ``alias X = DType.y`` declarations; any other text is a DType itself.
        dtype_name = renamed(self.dtype_aliases, dtype_expr)
        mapped = self.MOJO_DTYPE_TYPE_MAP.get(dtype_name)
        if mapped:
            return mapped
        mapped_type = self.type_map.get(dtype_name)
        if mapped_type:
            return mapped_type
        if dtype_expr in {"float", "int", "uint", "bool", "half", "double"}:
            return dtype_expr
        return None

    def split_top_level_comma_list(self, text):
        parts = []
        start = 0
        depth = 0
        quote = None
        for index, char in enumerate(text):
            if quote:
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char in "[({":
                depth += 1
            elif char in "])}":
                if depth:
                    depth -= 1
            elif char == "," and depth == 0:
                parts.append(text[start:index].strip())
                start = index + 1
        parts.append(text[start:].strip())
        return parts

    def normalize_type_expression_operators(self, mojo_type):
        """Normalize Mojo-only operators embedded in source-like type strings."""
        if not isinstance(mojo_type, str):
            return mojo_type
        mojo_type = self.normalize_mojo_function_type_text(mojo_type)
        mojo_type = re.sub(r"(?<=[\[,])\s*\*(?=[A-Za-z_`])", "", mojo_type)
        mojo_type = self.normalize_specialization_binding_arrows(mojo_type)
        mojo_type = re.sub(
            r"(?<=[A-Za-z0-9_\]])\[\](?=(?:\.|\)|,|\]|\s|$))",
            "",
            mojo_type,
        )
        mojo_type = re.sub(r"(?<=[\[,])\s*//\s*(?=,|\])", " /", mojo_type)
        mojo_type = re.sub(r"\s*//\s*", " / ", mojo_type)
        mojo_type = self.normalize_mlir_type_expressions(mojo_type)
        mojo_type = self.normalize_mlir_attr_type_expressions(mojo_type)
        mojo_type = self.normalize_post_generic_type_member_access(mojo_type)
        mojo_type = self.normalize_type_level_empty_calls(mojo_type)
        return self.normalize_inline_if_type_expressions(mojo_type)

    def normalize_type_level_empty_calls(self, mojo_type):
        return re.sub(r"(?<=\])\(\)(?=\[)", "", mojo_type)

    def normalize_specialization_binding_arrows(self, mojo_type):
        pattern = re.compile(
            r"(?P<value>(?:\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_.]*))"
            r"\s*->\s*"
            r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
        )

        def replace(match):
            previous = self.previous_nonspace_char(mojo_type, match.start())
            if previous not in {"[", ","}:
                return match.group(0)
            return f"{match.group('name')} = {match.group('value')}"

        return pattern.sub(replace, mojo_type)

    def previous_nonspace_char(self, text, end):
        index = end - 1
        while index >= 0:
            if not text[index].isspace():
                return text[index]
            index -= 1
        return None

    def normalize_mojo_function_type_text(self, mojo_type):
        if not isinstance(mojo_type, str):
            return mojo_type

        mojo_type = re.sub(r"\bfn(?=\s*(?:\[|\())", "def", mojo_type)
        mojo_type = re.sub(r"\s+abi\s*\([^)]*\)", "", mojo_type)
        return re.sub(
            r"\braises\s+[A-Za-z_][A-Za-z0-9_.]*(?:\[[^\]]*\])?\s*(?=->)",
            "raises ",
            mojo_type,
        )

    def is_mojo_function_type_text(self, value):
        if not isinstance(value, str):
            return False
        return re.match(r"^\s*(?:fn|def)\s*(?:\[|\()", value) is not None

    def normalize_post_generic_type_member_access(self, mojo_type):
        """Flatten Mojo type members after generic suffixes into CrossGL names."""
        previous = None
        while mojo_type != previous:
            previous = mojo_type
            mojo_type = self.flatten_one_post_generic_type_member_access(mojo_type)
        return mojo_type

    def flatten_one_post_generic_type_member_access(self, mojo_type):
        dot_index = self.find_post_generic_member_dot(mojo_type)
        if dot_index is None:
            return mojo_type

        close_index = dot_index - 1
        while close_index >= 0 and mojo_type[close_index].isspace():
            close_index -= 1
        open_index = self.find_matching_type_bracket_start(mojo_type, close_index)
        if open_index is None:
            return mojo_type

        base_start = open_index - 1
        while base_start >= 0 and re.match(r"[A-Za-z0-9_.]", mojo_type[base_start]):
            base_start -= 1
        base_start += 1
        if base_start == open_index:
            return mojo_type

        member_start = dot_index + 1
        member_end = member_start
        while member_end < len(mojo_type) and re.match(
            r"[A-Za-z0-9_]", mojo_type[member_end]
        ):
            member_end += 1
        if member_start == member_end:
            return mojo_type

        suffix_end = member_end
        member_args = ""
        next_index = member_end
        while next_index < len(mojo_type) and mojo_type[next_index].isspace():
            next_index += 1
        if next_index < len(mojo_type) and mojo_type[next_index] == "[":
            member_close = self.find_matching_type_bracket(mojo_type, next_index + 1)
            if member_close is not None:
                member_args = mojo_type[next_index + 1 : member_close].strip()
                suffix_end = member_close + 1

        base = mojo_type[base_start:open_index].strip()
        base_args = mojo_type[open_index + 1 : close_index].strip()
        member = mojo_type[member_start:member_end].strip()
        flattened_name = self.sanitize_identifier(f"{base}_{member}")

        combined_args = ", ".join(arg for arg in (base_args, member_args) if arg)
        replacement = (
            f"{flattened_name}[{combined_args}]" if combined_args else flattened_name
        )
        return mojo_type[:base_start] + replacement + mojo_type[suffix_end:]

    def find_post_generic_member_dot(self, mojo_type):
        index = 0
        while True:
            dot_index = mojo_type.find(".", index)
            if dot_index == -1:
                return None

            previous_index = dot_index - 1
            while previous_index >= 0 and mojo_type[previous_index].isspace():
                previous_index -= 1
            if previous_index >= 0 and mojo_type[previous_index] == "]":
                next_index = dot_index + 1
                if next_index < len(mojo_type) and re.match(
                    r"[A-Za-z_]", mojo_type[next_index]
                ):
                    return dot_index

            index = dot_index + 1

    def find_matching_type_bracket_start(self, text, close):
        if close < 0 or close >= len(text) or text[close] != "]":
            return None

        depth = 1
        quote = None
        index = close - 1
        while index >= 0:
            char = text[index]
            if quote:
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char == "]":
                depth += 1
            elif char == "[":
                depth -= 1
                if depth == 0:
                    return index
            index -= 1

        return None

    def normalize_mlir_type_expressions(self, mojo_type):
        def replace(match):
            return self.map_mlir_type_payload(
                self.decode_escaped_literal_payload(match.group(1))
            )

        mojo_type = self.MLIR_DOT_TYPE_EXPRESSION_PATTERN.sub(replace, mojo_type)
        return self.MLIR_BRACKET_TYPE_EXPRESSION_PATTERN.sub(replace, mojo_type)

    def normalize_mlir_attr_type_expressions(self, mojo_type):
        marker = "__mlir_attr["
        result = []
        index = 0

        while True:
            start = mojo_type.find(marker, index)
            if start == -1:
                result.append(mojo_type[index:])
                return "".join(result)

            result.append(mojo_type[index:start])
            payload_start = start + len(marker)
            end = self.find_matching_type_bracket(mojo_type, payload_start)
            if end is None:
                result.append(mojo_type[start:])
                return "".join(result)

            payload = mojo_type[payload_start:end]
            result.append(f"MLIRAttr_{self.sanitize_identifier(payload)}")
            index = end + 1

    def find_matching_type_bracket(self, text, start):
        depth = 1
        quote = None
        index = start

        while index < len(text):
            char = text[index]
            if quote:
                if char == "\\":
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    return index
            index += 1

        return None

    def normalize_inline_if_type_expressions(self, mojo_type):
        previous = None
        while mojo_type != previous:
            previous = mojo_type
            mojo_type = self.rewrite_first_inline_if_type_expression(mojo_type)
        return mojo_type

    def rewrite_first_inline_if_type_expression(self, text):
        if not isinstance(text, str):
            return text

        index = 0
        while True:
            if_index = text.find(" if ", index)
            if if_index == -1:
                return text

            else_index = self.find_inline_if_else(text, if_index + 4)
            if else_index == -1:
                index = if_index + 4
                continue

            true_start = self.find_inline_if_true_start(text, if_index)
            false_end = self.find_inline_if_false_end(text, else_index + 6)
            true_expr = text[true_start:if_index].strip()
            condition = text[if_index + 4 : else_index].strip()
            false_expr = text[else_index + 6 : false_end].strip()
            if not true_expr or not condition or not false_expr:
                index = if_index + 4
                continue

            replacement = f"({condition} ? {true_expr} : {false_expr})"
            if true_start > 0 and text[true_start - 1] == ",":
                replacement = f" {replacement}"
            return text[:true_start] + replacement + text[false_end:]

    def find_inline_if_else(self, text, start):
        depth = 0
        quote = None
        index = start
        while index < len(text):
            char = text[index]
            if quote:
                if char == "\\":
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char in "[({":
                depth += 1
            elif char in "])}":
                if depth:
                    depth -= 1
            elif depth == 0 and text.startswith(" else ", index):
                return index
            index += 1
        return -1

    def find_inline_if_true_start(self, text, if_index):
        depth = 0
        quote = None
        index = if_index - 1
        while index >= 0:
            char = text[index]
            if quote:
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char in "])}":
                depth += 1
            elif char in "[({":
                if depth:
                    depth -= 1
                else:
                    return index + 1
            elif char == "," and depth == 0:
                return index + 1
            index -= 1
        return 0

    def find_inline_if_false_end(self, text, start):
        depth = 0
        quote = None
        index = start
        while index < len(text):
            char = text[index]
            if quote:
                if char == "\\":
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char in "[({":
                depth += 1
            elif char in "])}":
                if depth:
                    depth -= 1
                else:
                    return index
            elif char == "," and depth == 0:
                return index
            index += 1
        return len(text)

    def strip_reference_type(self, mojo_type):
        if not isinstance(mojo_type, str):
            return mojo_type
        if not mojo_type.startswith("ref["):
            return mojo_type

        depth = 0
        for index, char in enumerate(mojo_type):
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    suffix = mojo_type[index + 1 :].lstrip()
                    return suffix or mojo_type
        return mojo_type

    def map_matrix_type(self, mojo_type):
        if not isinstance(mojo_type, str):
            return None

        match = self.MATRIX_TYPE_PATTERN.match(mojo_type)
        if not match:
            return None

        dtype, columns, rows = match.groups()
        prefix = self.MATRIX_DTYPE_PREFIXES.get(dtype)
        if prefix is None:
            return None

        if columns == rows and prefix in {"mat", "dmat"}:
            return f"{prefix}{columns}"
        return f"{prefix}{columns}x{rows}"

    def map_mlir_backtick_type(self, mojo_type):
        if not isinstance(mojo_type, str):
            return None

        match = self.MLIR_BACKTICK_TYPE_PATTERN.match(mojo_type)
        if not match:
            return None

        payload = self.decode_escaped_literal_payload(match.group(1))
        return self.map_mlir_type_payload(payload)

    def map_mlir_type_payload(self, payload):
        return self.MLIR_TYPE_MAP.get(
            payload, f"MLIR_{self.sanitize_identifier(payload)}"
        )

    def map_member_name(self, member):
        return self.map_identifier_name(member)

    def map_identifier_name(self, member):
        if not isinstance(member, str):
            return member

        payload = self.unquote_backtick_identifier(member)
        if payload is None:
            if member in self.CROSSGL_RESERVED_IDENTIFIERS:
                return f"{member}_"
            return member

        return self.sanitize_identifier(payload)

    def unquote_backtick_identifier(self, member):
        match = self.BACKTICK_IDENTIFIER_PATTERN.match(member)
        if not match:
            return None
        return self.decode_escaped_literal_payload(match.group(1))

    def decode_escaped_literal_payload(self, payload):
        return re.sub(r"\\(.)", r"\1", payload)

    def sanitize_identifier(self, name):
        sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
        if not sanitized:
            sanitized = "_".join(
                f"u{ord(char):x}" for char in name if not char.isspace()
            )
            if not sanitized:
                return "metadata"
        if sanitized[0].isdigit():
            sanitized = f"_{sanitized}"
        if sanitized.lower() in self.CROSSGL_RESERVED_IDENTIFIERS:
            return f"{sanitized}_"
        return sanitized

    def map_semantic(self, attributes):
        """Map Mojo decorators or attributes to CrossGL semantic annotations."""
        return self.map_attributes(attributes)

    def map_attributes(self, attributes):
        """Map Mojo decorators or attributes to CrossGL annotation syntax."""
        if not attributes:
            return ""

        mapped_attributes = []
        for attr in attributes:
            if hasattr(attr, "name"):
                mapped_attributes.append(self.map_attribute(attr))
        return " ".join(mapped_attributes)

    def map_attribute(self, attr):
        # ``semantic_map`` renames the Mojo spellings of CrossGL semantics (``vertex_id`` is ``gl_VertexID``); any
        # other attribute is written under its own name, as CrossGL spells it too.
        name = self.map_identifier_name(renamed(self.semantic_map, attr.name))
        args = getattr(attr, "args", getattr(attr, "arguments", [])) or []
        if not args:
            return f"@ {name}"

        args_str = ", ".join(self.generate_attribute_argument(arg) for arg in args)
        return f"@ {name}({args_str})"

    def generate_attribute_argument(self, arg):
        if isinstance(arg, str):
            return self.normalize_string_literal(arg).strip()
        return self.generate_expression(arg)

    def normalize_string_literal(self, value):
        literal_parts = self.split_string_literal(value)
        if literal_parts is None:
            return value

        _, quote, body = literal_parts
        return f'"{self.escape_double_quoted_string_body(body, quote)}"'

    def split_string_literal(self, value):
        if not isinstance(value, str):
            return None

        for quote in ("'", '"'):
            quote_index = value.find(quote)
            if quote_index == -1:
                continue
            prefix = value[:quote_index]
            if prefix and prefix not in self.STRING_LITERAL_PREFIXES:
                continue
            if value.endswith(quote):
                return prefix, quote, value[quote_index + 1 : -1]
        return None

    def escape_double_quoted_string_body(self, body, source_quote):
        escaped = []
        index = 0
        while index < len(body):
            char = body[index]
            if char == "\\" and index + 1 < len(body):
                next_char = body[index + 1]
                if source_quote == "'" and next_char == "'":
                    escaped.append(next_char)
                else:
                    escaped.append("\\" + next_char)
                index += 2
                continue

            if char == '"':
                escaped.append('\\"')
            else:
                escaped.append(char)
            index += 1
        return "".join(escaped)

    def map_function_attributes(self, func):
        attributes = list(getattr(func, "attributes", []) or [])
        is_entry = (
            self.current_function_is_mojo_gpu_kernel
            or self.current_function_is_stage_entry
        )
        if is_entry and not any(
            getattr(attr, "name", None) == "stage_entry" for attr in attributes
        ):
            written = self.map_identifier_name(func.name) != func.name
            attributes.append(
                AttributeNode("stage_entry", [f'"{func.name}"'] if written else [])
            )
        if not attributes:
            return ""

        non_stage_attributes = [
            attr
            for attr in attributes
            if not (hasattr(attr, "name") and attr.name in self.SHADER_STAGE_ATTRIBUTES)
        ]
        semantic = self.map_semantic(non_stage_attributes)
        return f" {semantic}" if semantic else ""

    def map_function(self, func_name, arg_count=None):
        mapped_name = self.map_identifier_name(func_name)
        if self.is_user_defined_function(func_name, arg_count):
            return mapped_name
        resolved_name = self.resolve_imported_function_name(func_name)
        mapped_function = self.function_map.get(resolved_name)
        if mapped_function:
            return mapped_function

        constructor_type = self.map_constructor_function(func_name)
        if constructor_type:
            return constructor_type

        return mapped_name

    def map_constructor_function(self, func_name):
        if not isinstance(func_name, str):
            return None
        if "." in func_name:
            return None

        mapped_type = self.map_type(func_name)
        if mapped_type == func_name:
            return None
        return mapped_type

    def map_operator(self, op):
        if op == "is":
            return "=="
        if op == "is not":
            return "!="
        if op == "@":
            return "*"
        if op == "@=":
            return "*="
        if op == ":=":
            return "="
        if op == "//":
            return "/"
        if op == "//=":
            return "/="
        return op
