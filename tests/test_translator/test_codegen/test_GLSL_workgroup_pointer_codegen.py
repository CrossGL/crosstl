import re

import pytest

import crosstl.translator
from crosstl.translator.ast import (
    IdentifierNode,
    MemberAccessNode,
    PointerAccessNode,
    UnaryOpNode,
)
from crosstl.translator.codegen.GLSL_codegen import (
    GLSLCodeGen,
    OpenGLWorkgroupPointerError,
)
from tests.test_translator.test_codegen.test_GLSL_codegen import (
    assert_glsl_compute_validates_if_available,
    glsl_expression_depends_on,
)


def test_atomic_add_through_workgroup_alias_preserves_base_and_access_offsets(
    tmp_path,
):
    shader = """
    shader WorkgroupPointerAtomicOffset {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup int values[16];
                threadgroup int* p = values + 5u;
                atomicAdd(p[2], 1);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+int\s+([A-Za-z_]\w*)\s*\[\s*16\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    assert backing is not None, generated
    assert re.search(r"\bint\s*\*", generated) is None, generated

    atomic_call = re.search(
        rf"\batomicAdd\s*\(\s*{re.escape(backing.group(1))}"
        r"\s*\[([^\]]+)\]\s*,\s*1\s*\)",
        generated,
    )
    assert atomic_call is not None, generated
    atomic_index = atomic_call.group(1)
    assert glsl_expression_depends_on(generated, atomic_index, "5u"), generated
    assert glsl_expression_depends_on(generated, atomic_index, "2"), generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "workgroup_pointer_atomic_offset",
    )


def test_pointer_element_assignment_does_not_rebind_pointer_alias(tmp_path):
    shader = """
    shader WorkgroupPointerElementAssignment {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float destination[8];
                threadgroup float source[8];
                threadgroup float* outValues = destination + 2u;
                threadgroup float* inValues = source + 3u;
                inValues[0] = 4.0;
                outValues[0] = inValues[0];
                outValues[1] = 5.0;
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    destination = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*destination)\s*\[\s*8\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    source = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*source)\s*\[\s*8\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    assert destination is not None, generated
    assert source is not None, generated
    copy = re.search(
        rf"\b{re.escape(destination.group(1))}\s*\[([^\]]+)\]\s*=\s*"
        rf"{re.escape(source.group(1))}\s*\[([^\]]+)\]\s*;",
        generated,
    )
    second_write = re.search(
        rf"\b{re.escape(destination.group(1))}\s*\[([^\]]+)\]\s*=\s*5\.0\s*;",
        generated,
    )
    assert copy is not None, generated
    assert second_write is not None, generated
    assert glsl_expression_depends_on(generated, copy.group(1), "2u"), generated
    assert glsl_expression_depends_on(generated, copy.group(2), "3u"), generated
    assert glsl_expression_depends_on(generated, second_write.group(1), "2u"), generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "workgroup_pointer_element_assignment",
    )


def test_ordinary_local_array_shadows_hoisted_workgroup_storage(tmp_path):
    shader = """
    shader WorkgroupStorageShadow {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup int values[4];
                values[0] = 1;
                {
                    int values[4];
                    values[0] = 7;
                }
                values[1] = 2;
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    shared = re.search(
        r"^shared\s+int\s+([A-Za-z_]\w*)\s*\[\s*4\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    assert shared is not None, generated
    shared_name = re.escape(shared.group(1))
    assert re.search(rf"\b{shared_name}\s*\[\s*0\s*\]\s*=\s*1\s*;", generated)
    assert re.search(rf"\b{shared_name}\s*\[\s*1\s*\]\s*=\s*2\s*;", generated)
    local_block = re.search(
        r"\{\s*int\s+values\s*\[\s*4\s*\]\s*;\s*"
        r"values\s*\[\s*0\s*\]\s*=\s*7\s*;\s*\}",
        generated,
        re.DOTALL,
    )
    assert local_block is not None, generated
    assert shared.group(1) not in local_block.group(0), generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "workgroup_storage_shadow",
    )


def test_value_parameter_shadows_global_workgroup_storage(tmp_path):
    shader = """
    shader GlobalWorkgroupParameterShadow {
        threadgroup int values[4];

        int increment(int values) {
            return values + 1;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                values[0] = increment(2);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bint\s+increment\s*\(\s*int\s+values\s*\)", generated)
    assert "return (values + 1);" in generated
    assert "values[0] = increment(2);" in generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "global_workgroup_parameter_shadow",
    )


_NULL_WORKGROUP_PARAMETER_LEXICAL_SHADOWS = (
    (
        "count_for_in",
        "",
        "for optionalValues in 2 { observe(optionalValues); }",
    ),
    (
        "range_for_in",
        "",
        "for optionalValues in 0..2 { observe(optionalValues); }",
    ),
    (
        "fixed_array_nested_for_in",
        "int values[2] = {0, 1};",
        (
            "for outer in 1 { "
            "for optionalValues in values { observe(optionalValues); } "
            "}"
        ),
    ),
    (
        "nested_block_local",
        "",
        "if (true) { int optionalValues = 1; observe(optionalValues); }",
    ),
    (
        "classic_for_local",
        "",
        (
            "for (int optionalValues = 0; optionalValues < 2; "
            "optionalValues++) { observe(optionalValues); }"
        ),
    ),
    (
        "switch_case_local",
        "",
        (
            "switch (1) { case 1: int optionalValues = 1; "
            "observe(optionalValues); break; default: break; }"
        ),
    ),
)


@pytest.mark.parametrize(
    ("scope_name", "declarations", "shadowed_body"),
    _NULL_WORKGROUP_PARAMETER_LEXICAL_SHADOWS,
)
def test_null_workgroup_parameter_lexical_shadow_is_not_pointer_use(
    tmp_path,
    scope_name,
    declarations,
    shadowed_body,
):
    shader = f"""
    shader NullWorkgroupParameterLexicalShadow {{
        void observe(int value) {{
            float observed = float(value);
        }}

        void route(threadgroup float* optionalValues) {{
            {declarations}
            {shadowed_body}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                route(true ? nullptr : storage);
            }}
        }}
    }}
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "nullptr" not in generated
    assert "optionalValues[" not in generated
    assert "float observed = float(value);" in generated
    assert re.search(r"\bobserve\w*\(optionalValues\);", generated), generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"null_workgroup_parameter_lexical_shadow_{scope_name}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


@pytest.mark.parametrize(
    ("use_name", "route_body"),
    (
        (
            "before_shadow",
            (
                "optionalValues[0] = 1.0; "
                "for optionalValues in 2 { observe(optionalValues); }"
            ),
        ),
        (
            "in_iterable",
            "for optionalValues in int(optionalValues[0]) { observe(optionalValues); }",
        ),
        (
            "after_shadow",
            (
                "for optionalValues in 2 { observe(optionalValues); } "
                "optionalValues[0] = 1.0;"
            ),
        ),
    ),
)
def test_null_workgroup_parameter_true_use_outside_shadow_fails_closed(
    use_name,
    route_body,
):
    shader = f"""
    shader NullWorkgroupParameterTrueUse {{
        void observe(int value) {{
            float observed = float(value);
        }}

        void route(threadgroup float* optionalValues) {{
            {route_body}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                route(true ? nullptr : storage);
            }}
        }}
    }}
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "route", use_name
    assert error.reason == "call-backing-unresolved", use_name


@pytest.mark.parametrize("int_uses_pointer", [False, True], ids=["safe", "unsafe"])
@pytest.mark.parametrize("int_overload_first", [True, False])
def test_null_workgroup_nested_forwarding_uses_call_lexical_type(
    tmp_path,
    int_uses_pointer,
    int_overload_first,
):
    integer_leaf_body = (
        "optionalValues[0] = float(selector + 1);"
        if int_uses_pointer
        else "float observed = float(selector);"
    )
    floating_forward_body = (
        "float observed = selector;"
        if int_uses_pointer
        else "optionalValues[0] = float(int(selector) + 100);"
    )
    integer_leaf = f"""
        void leaf(threadgroup float* optionalValues, int selector) {{
            {integer_leaf_body}
        }}
    """
    floating_leaf = """
        void leaf(threadgroup float* optionalValues, float selector) {
            optionalValues[0] = float(int(selector) + 200);
        }
    """
    integer_forward = """
        void forward(threadgroup float* optionalValues, int selector) {
            leaf(optionalValues, selector);
        }
    """
    floating_forward = f"""
        void forward(threadgroup float* optionalValues, float selector) {{
            {floating_forward_body}
        }}
    """
    if int_overload_first:
        overloads = integer_leaf + floating_leaf + integer_forward + floating_forward
    else:
        overloads = floating_leaf + integer_leaf + floating_forward + integer_forward
    shader = f"""
    shader NullWorkgroupNestedForInLexicalOverload {{
        {overloads}

        void dispatch(threadgroup float* optionalValues) {{
            float selector = 7.0;
            int selectors[2] = {{0, 1}};
            for outer in 1 {{
                for selector in selectors {{
                    forward(optionalValues, selector);
                }}
            }}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                dispatch(true ? nullptr : storage);
            }}
        }}
    }}
    """

    if int_uses_pointer:
        with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
            GLSLCodeGen().generate(crosstl.translator.parse(shader))

        error = exc_info.value
        assert error.function_name == "dispatch"
        assert error.reason == "call-backing-unresolved"
        return

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "nullptr" not in generated
    assert "optionalValues[" not in generated
    assert "float observed = float(selector);" in generated
    assert re.search(r"\bforward[A-Za-z0-9_]*\(selector\);", generated), generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"null_workgroup_nested_forwarding_{int_overload_first}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_null_workgroup_recursive_forwarding_fails_closed():
    shader = """
    shader NullWorkgroupRecursiveForwarding {
        void first(threadgroup float* optionalValues) {
            second(optionalValues);
        }

        void second(threadgroup float* optionalValues) {
            first(optionalValues);
        }

        void dispatch(threadgroup float* optionalValues) {
            first(optionalValues);
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                dispatch(true ? nullptr : storage);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "dispatch"
    assert error.reason == "call-backing-unresolved"


NULL_WORKGROUP_LOCAL_VIEW_SHADER = """
shader NullWorkgroupLocalView {{
    void merge_step(
        threadgroup float* values,
        threadgroup uint* indices,
        device float* output,
        device uint* order
    ) {{
        output[0] = values[0];
        {indices_use}
    }}

    void run(
        threadgroup float* tile,
        threadgroup uint* index_tile,
        device float* output,
        device uint* order
    ) {{
        threadgroup float* values = tile + 1;
        threadgroup uint* indices = {selection};
        {before_call}
        merge_step(values, indices, output, order);
    }}

    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

        void main(
            RWStructuredBuffer<float> output @buffer(0),
            RWStructuredBuffer<uint> order @buffer(1)
        ) {{
            threadgroup float tile[4];
            tile[1] = 2.0;
            run(tile, nullptr, output, order);
        }}
    }}
}}
"""


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param("false ? index_tile + 1 : nullptr", id="literal-conditional"),
        pytest.param("nullptr", id="literal-null"),
    ],
)
def test_statically_null_workgroup_pointer_local_is_folded(tmp_path, selection):
    # MLX's merge sort selects `ARG_SORT ? tgp_idxs + A_st : nullptr`; the
    # value sort passes `nullptr` for the index tile and never reads the view.
    shader = NULL_WORKGROUP_LOCAL_VIEW_SHADER.format(
        indices_use="if (false) { order[0] = indices[0]; }",
        selection=selection,
        before_call="",
    )

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert "nullptr" not in generated
    assert "indices" not in generated.replace("_indices_unused_", "_")
    assert "index_tile" not in generated.replace("_index_tile_unused_", "_")
    assert re.search(r"\buint\s*\*", generated) is None, generated
    assert "int values_offset = int((tile_offset + 1));" in generated
    assert re.search(
        r"\bmerge_step\w*\(int\(values_offset\), int\(output_offset\), "
        r"int\(order_offset\)\);",
        generated,
    ), generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"null_workgroup_local_{selection.split()[0]}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


@pytest.mark.parametrize(
    ("indices_use", "selection", "before_call", "reason"),
    [
        pytest.param(
            "order[0] = indices[0];",
            "false ? index_tile + 1 : nullptr",
            "",
            "backing-unresolved",
            id="observed",
        ),
        pytest.param(
            "if (false) { order[0] = indices[0]; }",
            "false ? index_tile + 1 : nullptr",
            "indices = nullptr;",
            "backing-unresolved",
            id="reassigned",
        ),
        pytest.param(
            "if (false) { order[0] = indices[0]; }",
            "true ? index_tile + 1 : nullptr",
            "",
            "call-backing-unresolved",
            id="live-arm",
        ),
    ],
)
def test_null_workgroup_pointer_local_with_live_use_fails_closed(
    indices_use, selection, before_call, reason
):
    shader = NULL_WORKGROUP_LOCAL_VIEW_SHADER.format(
        indices_use=indices_use,
        selection=selection,
        before_call=before_call,
    )

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.reason == reason


def test_null_workgroup_parameter_in_dead_literal_conditional_arm(tmp_path):
    shader = """
    shader NullWorkgroupLiteralConditional {
        void route(threadgroup float* optionalValues, device float* output) {
            output[0] = false ? optionalValues[0] : 0.5;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(RWStructuredBuffer<float> output @buffer(0)) {
                threadgroup float storage[1];
                route(nullptr, output);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert "nullptr" not in generated
    assert "optionalValues[" not in generated
    assert "output_[output_offset] = 0.5;" in generated
    assert re.search(r"\broute\w*\(int\(0\)\);", generated), generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "null_workgroup_dead_literal_arm",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_null_workgroup_parameter_in_live_literal_conditional_arm_fails_closed():
    shader = """
    shader NullWorkgroupLiveLiteralConditional {
        void route(threadgroup float* optionalValues, device float* output) {
            output[0] = true ? optionalValues[0] : 0.5;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(RWStructuredBuffer<float> output @buffer(0)) {
                threadgroup float storage[1];
                route(nullptr, output);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.function_name == "route"
    assert exc_info.value.reason == "call-backing-unresolved"


def test_bare_workgroup_pointer_expression_reports_structured_error():
    shader = """
    shader BareWorkgroupPointerExpression {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float values[8];
                threadgroup float* p = values + 1u;
                bool nonNull = p != nullptr;
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.parameter_name == "p"
    assert error.reason == "bare-pointer-expression"


def test_address_of_workgroup_pointer_reports_pointer_to_pointer_error():
    codegen = GLSLCodeGen()
    codegen.current_glsl_workgroup_pointer_aliases = {
        "p": {
            "kind": "workgroup-pointer",
            "root": "storage",
            "offset": "p_offset",
            "array_size": 8,
            "element_type": "float",
        }
    }

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        codegen.generate_expression(UnaryOpNode("&", IdentifierNode("p")))

    assert exc_info.value.parameter_name == "p"
    assert exc_info.value.reason == "address-of-pointer"


def test_workgroup_pointer_struct_member_access_materializes_pointee():
    codegen = GLSLCodeGen()
    codegen.current_glsl_workgroup_pointer_aliases = {
        "p": {
            "kind": "workgroup-pointer",
            "root": "storage",
            "offset": "p_offset",
            "array_size": 8,
            "element_type": "Cell",
        }
    }
    codegen.local_variable_types["p"] = "Cell*"
    codegen.structs_by_name["Cell"] = object()
    codegen.struct_member_types["Cell"] = {"value": "int"}

    arrow = PointerAccessNode(IdentifierNode("p"), "value")
    dot = MemberAccessNode(IdentifierNode("p"), "value")

    assert codegen.generate_expression(arrow) == "storage[p_offset].value"
    assert codegen.generate_expression(dot) == "storage[p_offset].value"
    assert codegen.expression_result_type(arrow) == "int"
    assert codegen.expression_result_type(dot) == "int"


def test_workgroup_float_atomic_uses_word_backing():
    shader = """
    shader WorkgroupPointerFloatAtomic {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float values[8];
                threadgroup float* p = values;
                atomicAdd(p[0], 1.0);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))
    assert "shared uint main_values[8];" in generated
    assert "atomicCompSwap(main_values[" in generated
    assert "uintBitsToFloat(" in generated
    assert "crossgl_pending_float_atomic" not in generated


def test_generic_workgroup_pointer_helper_specializes_without_pointer(tmp_path):
    shader = """
    shader GenericWorkgroupPointerHelper {
        generic<T> fn read_value(threadgroup T* values, uint index) -> T {
            return values[index];
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[8];
                threadgroup float* p = storage + 3u;
                float observed = read_value(p, 2u);
                storage[0] = observed;
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*)\s*\[\s*8\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    assert backing is not None, generated
    assert re.search(r"\b(?:T|float)\s*\*", generated) is None, generated

    helper = re.search(
        r"\bfloat\s+(?P<name>read_value_float[A-Za-z0-9_]*)\s*"
        r"\((?P<params>[^)]*)\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert helper is not None, generated
    assert "*" not in helper.group("params"), generated
    assert re.search(r"\buint\s+index\b", helper.group("params")), generated
    assert re.search(r"\bint\s+[A-Za-z_]\w*offset\b", helper.group("params")), generated

    helper_access = re.search(
        rf"\b{re.escape(backing.group(1))}\s*\[([^\]]+)\]",
        helper.group("body"),
    )
    assert helper_access is not None, generated
    assert "index" in helper_access.group(1), generated
    assert "offset" in helper_access.group(1), generated
    assert re.search(
        rf"\b{re.escape(helper.group('name'))}\s*\([^;]*\)\s*;",
        generated,
    ), generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "generic_workgroup_pointer_helper",
    )


def test_nested_workgroup_pointer_helpers_preserve_bounded_backing_view(tmp_path):
    shader = """
    shader NestedWorkgroupPointerHelpers {
        void leaf(threadgroup float* values) {
            values[0] = values[1];
        }

        void middle(threadgroup float* values) {
            leaf(values + 4u);
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[64];
                middle(sharedValues + lane * 8u);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*)\s*\[\s*64\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    assert backing is not None, generated
    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    leaf = re.search(
        r"\bvoid\s+(?P<name>leaf[A-Za-z0-9_]*)\s*"
        r"\((?P<params>[^)]*)\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert leaf is not None, generated
    accesses = re.findall(
        rf"\b{re.escape(backing.group(1))}\s*\[([^\]]+)\]",
        leaf.group("body"),
    )
    assert len(accesses) == 2, generated
    assert all("offset" in expression for expression in accesses), generated
    assert any("1" in expression for expression in accesses), generated
    assert "gl_LocalInvocationIndex" in generated, generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "nested_workgroup_pointer_helpers",
    )


@pytest.mark.parametrize("iterable", ("0..1", "1"), ids=("range", "count"))
def test_for_in_range_and_count_patterns_prove_workgroup_access(
    tmp_path,
    iterable,
):
    shader = """
    shader ForInWorkgroupPointerProvenIndex {
        void fill(threadgroup float* values) {
            int i = 7;
            for i in ITERABLE {
                values[i] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """.replace("ITERABLE", iterable)

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert "int i = 7;" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"for_in_workgroup_interval_{iterable.replace('.', '_')}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


@pytest.mark.parametrize(
    "iterable",
    (pytest.param("0..limit", id="range"), pytest.param("limit", id="count")),
)
def test_for_in_same_name_bound_preserves_workgroup_iteration(tmp_path, iterable):
    shader = """
    shader ForInWorkgroupPointerSameNameBound {
        void fill(threadgroup float* values) {
            int limit = 1;
            for limit in ITERABLE {
                values[limit] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """.replace("ITERABLE", iterable)

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert (
        "for (int limit_crossgl_index = 0; "
        "limit_crossgl_index < limit; ++limit_crossgl_index)" in generated
    )
    assert "int limit = limit_crossgl_index;" in generated
    assert "for (int limit = 0; limit < limit;" not in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"for_in_workgroup_same_name_bound_{iterable.replace('.', '_')}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


@pytest.mark.parametrize(
    "iterable",
    (pytest.param("0..1", id="range"), pytest.param("1", id="count")),
)
def test_for_in_pattern_shadows_workgroup_pointer_alias(tmp_path, iterable):
    shader = """
    shader WorkgroupPointerAliasShadowedByForIn {
        void fill(threadgroup float* index, threadgroup float* values) {
            for index in ITERABLE {
                values[index] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float shadowed[1];
                threadgroup float result[1];
                fill(shadowed, result);
            }
        }
    }
    """.replace("ITERABLE", iterable)

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert "for (int index = 0; index < 1; ++index)" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"for_in_workgroup_pointer_alias_shadow_{iterable.replace('.', '_')}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


_WORKGROUP_FOR_IN_BOUND_MUTATIONS = (
    pytest.param("", "limit = 4;", id="direct"),
    pytest.param(
        "",
        "if (i == 0) { limit = 4; }",
        id="conditional",
    ),
    pytest.param(
        "void expand(int values[1]) { values[0] = 4; }",
        "expand(&limit);",
        id="addressed",
    ),
    pytest.param(
        "void expand(out int value) { value = 4; }",
        "expand(limit);",
        id="out",
    ),
    pytest.param(
        "void expand(inout int value) { value = 4; }",
        "expand(limit);",
        id="inout",
    ),
    pytest.param("", "atomicAdd(limit, 3);", id="atomic"),
)


@pytest.mark.parametrize(
    "iterable",
    (pytest.param("0..limit", id="range"), pytest.param("limit", id="count")),
)
@pytest.mark.parametrize(("helper", "mutation"), _WORKGROUP_FOR_IN_BOUND_MUTATIONS)
def test_for_in_mutated_bound_invalidates_workgroup_access_interval(
    iterable,
    helper,
    mutation,
):
    shader = """
    shader ForInWorkgroupPointerMutatedBound {
        HELPER

        void fill(threadgroup float* values) {
            int limit = 1;
            for i in ITERABLE {
                MUTATION
                values[i] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """
    shader = (
        shader.replace("HELPER", helper)
        .replace("ITERABLE", iterable)
        .replace("MUTATION", mutation)
    )

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


def test_assumed_ranges_trust_workgroup_accesses_without_a_bound():
    shader = """
    shader WorkgroupPointerUnknownBound {
        void fill(threadgroup float* values, uint limit) {
            for (uint i = 0u; i < limit; i++) { values[INDEX] = 1.0; }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float storage[4];
                fill(storage, group.x);
            }
        }
    }
    """

    def generate(index, policy):
        generator = GLSLCodeGen()
        generator.set_index_ranges(policy)
        return generator.generate(
            crosstl.translator.parse(shader.replace("INDEX", index))
        )

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        generate("i", "proved")
    assert exc_info.value.reason == "unprovable-view-access"
    assert "shared float" in generate("i", "assumed")

    # An access that is known to be outside stays refused.
    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        generate("4u", "assumed")
    assert exc_info.value.reason == "view-out-of-bounds"


def test_for_in_vector_component_bound_mutation_invalidates_workgroup_access(
    tmp_path,
):
    shader = """
    shader ForInWorkgroupPointerVectorBound {
        void fill(threadgroup float* values, int2 bounds) {
            for i in 0..bounds.x {
                MUTATION
                values[i] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage, int2(1, 0));
            }
        }
    }
    """

    for case_name, mutation in (
        ("unchanged", ""),
        ("unrelated_component", "bounds.y = 4;"),
    ):
        stable = GLSLCodeGen().generate(
            crosstl.translator.parse(shader.replace("MUTATION", mutation))
        )
        assert_glsl_compute_validates_if_available(
            stable,
            tmp_path,
            f"for_in_workgroup_vector_bound_{case_name}",
            spirv_target="spirv1.3",
            validate_spirv=True,
        )

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(
            crosstl.translator.parse(shader.replace("MUTATION", "bounds.x = 4;"))
        )

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


@pytest.mark.parametrize("iterable", ("0..1", "1"), ids=("range", "count"))
def test_for_in_pattern_mutation_after_workgroup_access_fails_closed(iterable):
    shader = """
    shader ForInWorkgroupPointerLatePatternMutation {
        void fill(threadgroup float* values) {
            for i in ITERABLE {
                values[i] = 1.0;
                i = 4;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """.replace("ITERABLE", iterable)

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


def test_for_in_body_mutation_invalidates_post_loop_workgroup_interval():
    shader = """
    shader ForInWorkgroupPointerPostLoopMutation {
        void expand(inout int value) {
            value = 4;
        }

        void fill(threadgroup float* values) {
            int limit = 0;
            for i in 0..1 {
                expand(limit);
            }
            values[limit] = 1.0;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


def test_for_in_fixed_array_pattern_cannot_inherit_workgroup_access_interval():
    shader = """
    shader ForInWorkgroupPointerShadowedIndex {
        void fill(threadgroup float* values) {
            int i = 0;
            int selectors[1] = {7};
            for i in selectors {
                values[i] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[1];
                fill(storage);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


def test_for_in_fixed_array_vector_pattern_clears_workgroup_component_intervals():
    shader = """
    shader ForInWorkgroupPointerShadowedVectorIndex {
        void fill(threadgroup float* values, uint3 lane) {
            uint3 selectors[1] = {uint3(7u, 0u, 0u)};
            for lane in selectors {
                values[lane.x] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 lane @ gl_LocalInvocationID) {
                threadgroup float storage[1];
                fill(storage, lane);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


@pytest.mark.parametrize("iterable", ("0..2", "2"), ids=("range", "count"))
def test_for_in_address_mutated_pattern_invalidates_workgroup_access_interval(
    iterable,
):
    shader = """
    shader ForInWorkgroupPointerMutatedIndex {
        void advance(int values[1]) {
            values[0] += 1;
        }

        void fill(threadgroup float* values) {
            for i in ITERABLE {
                advance(&i);
                values[i] = 1.0;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float storage[3];
                fill(storage);
            }
        }
    }
    """.replace("ITERABLE", iterable)

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert exc_info.value.parameter_name == "values"
    assert exc_info.value.reason == "unprovable-view-access"


def test_exact_subgroup_branch_proves_bounded_workgroup_view(tmp_path):
    shader = """
    shader ExactSubgroupWorkgroupView {
        void accumulate(threadgroup float* values, uint subgroup_id) {
            uint segment = subgroup_id % 8u;
            threadgroup float* view = values + segment * 2u;
            if (segment == 0u) {
                for (uint peer = 1u; peer < 8u; peer++) {
                    view[peer * 2u] += 1.0;
                }
            }
        }

        compute {
            layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

            void main(uint subgroup_id @ gl_SubgroupID) @ WaveSize(32) {
                threadgroup float storage[16];
                accumulate(storage, subgroup_id);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "#define CROSSTL_REQUIRED_SUBGROUP_WIDTH 32u" in generated
    assert "if (gl_SubgroupSize != CROSSTL_REQUIRED_SUBGROUP_WIDTH)" in generated
    assert "gl_SubgroupID" in generated
    assert "uint segment = (subgroup_id % 8u);" in generated
    assert "if ((segment == 0u))" in generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "exact_subgroup_workgroup_view",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_unchanged_loop_preserves_refinable_workgroup_view(tmp_path):
    shader = """
    shader LoopBeforeRefinedWorkgroupView {
        void accumulate(threadgroup float* values, uint subgroup_id) {
            uint segment = subgroup_id % 8u;
            threadgroup float* view = values + segment * 2u;
            for (uint local = 0u; local < 1u; local++) {
                view[local] += 1.0;
            }
            if (segment == 0u) {
                for (uint peer = 1u; peer < 8u; peer++) {
                    view[peer * 2u] += 1.0;
                }
            }
        }

        compute {
            layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

            void main(uint subgroup_id @ gl_SubgroupID) @ WaveSize(32) {
                threadgroup float storage[16];
                accumulate(storage, subgroup_id);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "uint segment = (subgroup_id % 8u);" in generated
    assert "if ((segment == 0u))" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "loop_before_refined_workgroup_view",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_exact_subgroup_range_rejects_unconditional_out_of_bounds_view():
    shader = """
    shader ExactSubgroupOutOfBoundsWorkgroupView {
        void accumulate(threadgroup float* values, uint subgroup_id) {
            uint segment = subgroup_id % 8u;
            threadgroup float* view = values + segment * 2u;
            for (uint peer = 1u; peer < 8u; peer++) {
                view[peer * 2u] += 1.0;
            }
        }

        compute {
            layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

            void main(uint subgroup_id @ gl_SubgroupID) @ WaveSize(32) {
                threadgroup float storage[16];
                accumulate(storage, subgroup_id);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "accumulate"
    assert error.parameter_name == "values"
    assert error.reason == "view-out-of-bounds"


def test_workgroup_view_branch_requires_exact_subgroup_width():
    shader = """
    shader UnspecifiedSubgroupWorkgroupView {
        void accumulate(threadgroup float* values, uint subgroup_id) {
            uint segment = subgroup_id % 8u;
            threadgroup float* view = values + segment * 2u;
            if (segment == 0u) {
                for (uint peer = 1u; peer < 8u; peer++) {
                    view[peer * 2u] += 1.0;
                }
            }
        }

        compute {
            layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

            void main(uint subgroup_id @ gl_SubgroupID) {
                threadgroup float storage[16];
                accumulate(storage, subgroup_id);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "accumulate"
    assert error.parameter_name == "values"
    assert error.reason == "unprovable-view-access"


def test_address_taken_offset_rejects_stale_branch_refinement():
    shader = """
    shader AddressTakenWorkgroupViewOffset {
        void reset(thread uint* value) {
            *value = 0u;
        }

        void accumulate(threadgroup float* values, uint subgroup_id) {
            uint segment = subgroup_id % 8u;
            threadgroup float* view = values + segment * 2u;
            reset(&segment);
            if (segment == 0u) {
                for (uint peer = 1u; peer < 8u; peer++) {
                    view[peer * 2u] += 1.0;
                }
            }
        }

        compute {
            layout(local_size_x = 32, local_size_y = 8, local_size_z = 1) in;

            void main(uint subgroup_id @ gl_SubgroupID) @ WaveSize(32) {
                threadgroup float storage[16];
                accumulate(storage, subgroup_id);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "accumulate"
    assert error.parameter_name == "values"
    assert error.reason == "view-out-of-bounds"


def test_nested_workgroup_pointer_helper_rejects_out_of_bounds_view():
    shader = """
    shader OutOfBoundsWorkgroupPointerHelpers {
        void leaf(threadgroup float* values) {
            values[0] = values[1];
        }

        void middle(threadgroup float* values) {
            leaf(values + 1u);
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float sharedValues[8];
                middle(sharedValues + 7u);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "leaf"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    assert "8" in error.offset_expression
    assert error.materialization_name is not None
    assert error.reason == "view-out-of-bounds"


def test_local_invocation_vector_components_prove_workgroup_access(tmp_path):
    shader = """
    shader LocalInvocationVectorWorkgroupAccess {
        void fill(threadgroup float* values, uint3 lid) {
            values[lid.x] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 lid @ gl_LocalInvocationID) {
                threadgroup float sharedValues[8];
                fill(sharedValues, lid);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "gl_LocalInvocationID" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "local_invocation_vector_workgroup_access",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_local_invocation_vector_components_reject_out_of_bounds_access():
    shader = """
    shader OutOfBoundsLocalInvocationVectorWorkgroupAccess {
        void fill(threadgroup float* values, uint3 lid) {
            values[lid.x] = 1.0;
        }

        compute {
            layout(local_size_x = 9, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 lid @ gl_LocalInvocationID) {
                threadgroup float sharedValues[8];
                fill(sharedValues, lid);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "fill"
    assert error.parameter_name == "values"
    assert error.reason == "view-out-of-bounds"


def test_unbounded_workgroup_id_vector_component_remains_rejected():
    shader = """
    shader UnboundedWorkgroupIdVectorWorkgroupAccess {
        void fill(threadgroup float* values, uint3 group) {
            values[group.x] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float sharedValues[8];
                fill(sharedValues, group);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "fill"
    assert error.parameter_name == "values"
    assert error.reason == "unprovable-view-access"


def test_single_invocation_workgroup_proves_subgroup_index_and_count(tmp_path):
    shader = """
    shader SingleInvocationSubgroupWorkgroupAccess {
        void fill(threadgroup float* values, uint group, uint groups) {
            values[group] = 1.0;
            values[groups - 1u] = 2.0;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(
                uint group @ gl_SubgroupID,
                uint groups @ gl_NumSubgroups
            ) {
                threadgroup float sharedValues[1];
                fill(sharedValues, group, groups);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "gl_SubgroupID" in generated
    assert "gl_NumSubgroups" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "single_invocation_subgroup_workgroup_access",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_workgroup_pointer_helper_rejects_unbounded_runtime_offset():
    shader = """
    shader UnboundedWorkgroupPointerOffset {
        void write_value(threadgroup float* values) {
            values[0] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float sharedValues[64];
                write_value(sharedValues + group.x);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "write_value"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    assert "group.x" in error.offset_expression
    assert error.materialization_name is not None
    assert error.reason == "unprovable-view-offset"


def test_workgroup_pointer_helper_proves_bounded_loop_accesses(tmp_path):
    shader = """
    shader BoundedWorkgroupPointerLoop {
        void fill_values(threadgroup int* values) {
            for (int index = 0; index < 4; index++) {
                values[index] = index;
            }
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup int sharedValues[8];
                fill_values(sharedValues + 2);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bint\s*\*", generated) is None, generated
    helper = re.search(
        r"\bvoid\s+fill_values[A-Za-z0-9_]*\s*" r"\([^)]*\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert helper is not None, generated
    assert "main_sharedValues" in helper.group("body"), generated
    assert "values_offset" in helper.group("body"), generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "bounded_workgroup_pointer_loop",
    )


def test_workgroup_pointer_helper_proves_min_limited_accesses(tmp_path):
    shader = """
    shader MinLimitedWorkgroupPointerAccess {
        void load_pair(
            threadgroup float* values,
            uint candidate,
            uint max_index
        ) {
            uint index = candidate;
            index = min(index, max_index);
            values[index] = 1.0;
            values[index + 1u] = 2.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[8];
                load_pair(sharedValues, lane, 6u);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*)\s*\[\s*8\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    helper = re.search(
        r"\bvoid\s+load_pair[A-Za-z0-9_]*\s*" r"\([^)]*\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert backing is not None, generated
    assert helper is not None, generated
    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert re.search(
        r"\bindex\s*=\s*min\s*\(\s*index\s*,\s*max_index\s*\)",
        helper.group("body"),
    ), generated
    accesses = re.findall(
        rf"\b{re.escape(backing.group(1))}\s*\[([^\]]+)\]",
        helper.group("body"),
    )
    assert len(accesses) == 2, generated
    assert any("1u" in expression or "+ 1" in expression for expression in accesses)

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "min_limited_workgroup_pointer_access",
    )


def test_workgroup_pointer_helper_rejects_min_limited_out_of_bounds_access():
    shader = """
    shader OutOfBoundsMinLimitedWorkgroupPointerAccess {
        void load_pair(
            threadgroup float* values,
            uint candidate,
            uint max_index
        ) {
            uint index = candidate;
            index = min(index, max_index);
            values[index] = 1.0;
            values[index + 1u] = 2.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[8];
                load_pair(sharedValues, lane, 7u);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "load_pair"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    assert error.reason == "view-out-of-bounds"


def test_workgroup_pointer_helper_rejects_min_with_unprovable_operand():
    shader = """
    shader UnprovableMinLimitedWorkgroupPointerAccess {
        void load_pair(
            threadgroup float* values,
            uint candidate,
            uint max_index
        ) {
            uint index = candidate;
            index = min(index, max_index);
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float sharedValues[8];
                load_pair(sharedValues, group.x, 6u);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "load_pair"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    assert error.reason == "unprovable-view-access"


def test_entry_scoped_workgroup_access_assertion_proves_runtime_range(tmp_path):
    shader = """
    shader AssertedWorkgroupPointerAccess {
        void store_value(threadgroup float* values, uint index) {
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float sharedValues[8];
                store_value(sharedValues, group.x);
            }
        }
    }
    """

    generated = (
        GLSLCodeGen()
        .set_workgroup_access_assertions(
            [
                {
                    "entry_point": "main",
                    "function": "store_*",
                    "parameter": "values",
                    "minimum": 0,
                    "maximum": 7,
                }
            ]
        )
        .generate(crosstl.translator.parse(shader))
    )

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert "gl_WorkGroupID.x" in generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "asserted_workgroup_pointer_access",
    )


def test_workgroup_access_assertion_does_not_apply_to_another_entry():
    shader = """
    shader UnmatchedWorkgroupPointerAccess {
        void store_value(threadgroup float* values, uint index) {
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main(uint3 group @ gl_WorkGroupID) {
                threadgroup float sharedValues[8];
                store_value(sharedValues, group.x);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        (
            GLSLCodeGen()
            .set_workgroup_access_assertions(
                [
                    {
                        "entry_point": "other_entry",
                        "function": "store_value",
                        "parameter": "values",
                        "minimum": 0,
                        "maximum": 7,
                    }
                ]
            )
            .generate(crosstl.translator.parse(shader))
        )

    assert exc_info.value.entry_point == "main"
    assert exc_info.value.reason == "unprovable-view-access"


def test_workgroup_access_assertion_rejects_static_contradiction():
    shader = """
    shader ContradictoryWorkgroupPointerAccess {
        void store_value(threadgroup float* values) {
            values[9] = 1.0;
        }

        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float sharedValues[8];
                store_value(sharedValues);
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        (
            GLSLCodeGen()
            .set_workgroup_access_assertions(
                [
                    {
                        "entry_point": "main",
                        "function": "store_value",
                        "parameter": "values",
                        "minimum": 0,
                        "maximum": 7,
                    }
                ]
            )
            .generate(crosstl.translator.parse(shader))
        )

    assert exc_info.value.asserted_range == (0, 7)
    assert exc_info.value.reason == "asserted-access-conflict"


def test_workgroup_pointer_helper_proves_max_limited_accesses(tmp_path):
    shader = """
    shader MaxLimitedWorkgroupPointerAccess {
        void store_value(
            threadgroup float* values,
            int candidate,
            int floor_index
        ) {
            int index = max(candidate, floor_index);
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[4];
                store_value(sharedValues, int(lane) - 4, 2);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*)\s*\[\s*4\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    helper = re.search(
        r"\bvoid\s+store_value[A-Za-z0-9_]*\s*" r"\([^)]*\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert backing is not None, generated
    assert helper is not None, generated
    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert re.search(
        r"\bindex\s*=\s*max\s*\(\s*candidate\s*,\s*floor_index\s*\)",
        helper.group("body"),
    ), generated
    accesses = re.findall(
        rf"\b{re.escape(backing.group(1))}\s*\[([^\]]+)\]",
        helper.group("body"),
    )
    assert len(accesses) == 1, generated

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "max_limited_workgroup_pointer_access",
    )


def test_workgroup_pointer_helper_proves_clamped_accesses(tmp_path):
    shader = """
    shader ClampedWorkgroupPointerAccess {
        void store_pair(
            threadgroup float* values,
            int candidate,
            int lower_index,
            int upper_index
        ) {
            int index = clamp(candidate, lower_index, upper_index);
            values[index] = 1.0;
            values[index + 1] = 2.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[5];
                store_pair(sharedValues, int(lane) - 2, 1, 3);
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    backing = re.search(
        r"^shared\s+float\s+([A-Za-z_]\w*)\s*\[\s*5\s*\]\s*;",
        generated,
        re.MULTILINE,
    )
    helper = re.search(
        r"\bvoid\s+store_pair[A-Za-z0-9_]*\s*" r"\([^)]*\)\s*\{(?P<body>.*?)^\}",
        generated,
        re.MULTILINE | re.DOTALL,
    )
    assert backing is not None, generated
    assert helper is not None, generated
    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert re.search(
        r"\bindex\s*=\s*clamp\s*\(\s*candidate\s*,\s*lower_index\s*,\s*"
        r"upper_index\s*\)",
        helper.group("body"),
    ), generated
    accesses = re.findall(
        rf"\b{re.escape(backing.group(1))}\s*\[([^\]]+)\]",
        helper.group("body"),
    )
    assert len(accesses) == 2, generated
    assert any("+ 1" in expression for expression in accesses)

    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "clamped_workgroup_pointer_access",
    )


@pytest.mark.parametrize(
    "bounds",
    ["5, 3", "int(group.x), 6"],
    ids=["reversed-bounds", "runtime-lower-bound"],
)
def test_workgroup_pointer_helper_rejects_unprovable_clamp_bounds(bounds):
    shader = """
    shader UnprovableClampBounds {
        void store_value(
            threadgroup float* values,
            int candidate,
            int lower_index,
            int upper_index
        ) {
            int index = clamp(candidate, lower_index, upper_index);
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(
                uint lane @ gl_LocalInvocationIndex,
                uint3 group @ gl_WorkGroupID
            ) {
                threadgroup float sharedValues[8];
                store_value(sharedValues, int(lane), CLAMP_BOUNDS);
            }
        }
    }
    """.replace("CLAMP_BOUNDS", bounds)

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "store_value"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    assert error.reason == "unprovable-view-access"


def test_workgroup_pointer_helper_does_not_assume_shadowed_min_semantics():
    shader = """
    shader ShadowedMinWorkgroupPointerAccess {
        int min(int left, int right) {
            return left + right;
        }

        void store_value(threadgroup float* values, int candidate) {
            int index = min(candidate, 0);
            values[index] = 1.0;
        }

        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;

            void main(uint lane @ gl_LocalInvocationIndex) {
                threadgroup float sharedValues[4];
                store_value(sharedValues, int(lane));
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "store_value"
    assert error.parameter_name == "values"
    assert error.backing_name is not None and error.backing_name.endswith(
        "sharedValues"
    )
    # The helper is analyzed as written: min(candidate, 0) returns candidate + 0, so a lane
    # index in 0..7 overruns the four shared elements. Builtin min semantics would accept it.
    assert error.reason == "view-out-of-bounds"


_WORKGROUP_CONTROL_FLOW_DIRECT_ACCESS_CASES = (
    pytest.param(
        "{ values += 4u; } values[0] = 1.0;",
        id="nested-block-pointer-mutation",
    ),
    pytest.param(
        "for i in int(values[2]) { values[0] = float(i); }",
        id="for-in-iterable-access",
    ),
    pytest.param(
        "for (int i = 0; i < 1; i = int(values[2])) { " "values[0] = float(i); }",
        id="classic-for-update-access",
    ),
    pytest.param(
        "while (values[2] > 0.0) { values[0] = 1.0; break; }",
        id="while-condition-access",
    ),
    pytest.param(
        "do { values[0] = 1.0; } while (values[2] > 0.0);",
        id="do-while-condition-access",
    ),
)


@pytest.mark.parametrize("body", _WORKGROUP_CONTROL_FLOW_DIRECT_ACCESS_CASES)
def test_workgroup_pointer_control_flow_subexpressions_reject_out_of_bounds_access(
    body,
):
    shader = f"""
    shader WorkgroupControlFlowDirectAccess {{
        void fill(threadgroup float* values) {{
            {body}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                fill(storage);
            }}
        }}
    }}
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "fill"
    assert error.parameter_name == "values"
    assert error.reason == "view-out-of-bounds"


_WORKGROUP_CONTROL_FLOW_CARRIED_STATE_CASES = (
    pytest.param(
        "if (flag) { values += 4u; } values[0] = 1.0;",
        "view-out-of-bounds",
        id="conditional-pointer-mutation",
    ),
    pytest.param(
        "for (int i = 0; i < 1; i++) { values += 4u; } " "values[0] = 1.0;",
        "view-out-of-bounds",
        id="exact-for-pointer-mutation",
    ),
    pytest.param(
        "for i in 1 { values += 4u; } values[0] = 1.0;",
        "view-out-of-bounds",
        id="exact-for-in-pointer-mutation",
    ),
    pytest.param(
        "while (flag) { values += 4u; flag = false; } values[0] = 1.0;",
        "unprovable-view-access",
        id="while-pointer-mutation",
    ),
    pytest.param(
        "do { values += 4u; } while (false); values[0] = 1.0;",
        "view-out-of-bounds",
        id="single-do-while-pointer-mutation",
    ),
    pytest.param(
        "switch (selector) { case 0: values += 4u; break; default: break; } "
        "values[0] = 1.0;",
        "unprovable-view-access",
        id="switch-pointer-mutation",
    ),
    pytest.param(
        "loop { values[0] = 1.0; values += 4u; }",
        "unprovable-view-access",
        id="repeated-loop-pointer-mutation",
    ),
    pytest.param(
        "int i = 0; i++; values[i] = 1.0;",
        "view-out-of-bounds",
        id="post-incremented-index",
    ),
    pytest.param(
        "int i = 0; ++i; values[i] = 1.0;",
        "view-out-of-bounds",
        id="pre-incremented-index",
    ),
    pytest.param(
        "int i = 0; for (int j = 0; j < 1; j++) { i = 4; } " "values[i] = 1.0;",
        "unprovable-view-access",
        id="loop-carried-index-mutation",
    ),
)


@pytest.mark.parametrize(
    ("body", "reason"),
    _WORKGROUP_CONTROL_FLOW_CARRIED_STATE_CASES,
)
def test_workgroup_pointer_control_flow_carried_state_fails_closed(body, reason):
    shader = f"""
    shader WorkgroupControlFlowCarriedState {{
        void fill(threadgroup float* values, bool flag, int selector) {{
            {body}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                fill(storage, true, 0);
            }}
        }}
    }}
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as exc_info:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))

    error = exc_info.value
    assert error.function_name == "fill"
    assert error.parameter_name == "values"
    assert error.reason == reason


@pytest.mark.parametrize(
    ("scope_name", "body"),
    (
        pytest.param(
            "scalar-index",
            "int i = 0; { int i = 4; i++; } values[i] = 1.0;",
            id="scalar-index",
        ),
        pytest.param(
            "pointer-name",
            "{ int values = 4; values++; } values[0] = 1.0;",
            id="pointer-name",
        ),
    ),
)
def test_workgroup_pointer_nested_block_shadows_preserve_outer_bounds(
    tmp_path,
    scope_name,
    body,
):
    shader = f"""
    shader WorkgroupControlFlowLexicalShadow {{
        void fill(threadgroup float* values) {{
            {body}
        }}

        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

            void main() {{
                threadgroup float storage[1];
                fill(storage);
            }}
        }}
    }}
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert re.search(r"\bfloat\s*\*", generated) is None, generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        f"workgroup_control_flow_lexical_shadow_{scope_name}",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_shared_arrays_of_arrays_keep_every_subscript(tmp_path):
    # MLX's Winograd transforms stage tiles in threadgroup T Ws[BO][R][R][BC];
    # adding the subscripts as flat offsets would alias distinct rows.
    shader = """
    shader SharedArraysOfArrays {
        compute {
            layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;

            void main(uvec3 lid @gl_LocalInvocationID) {
                threadgroup float rows[4][32];
                threadgroup float cube[2][4][32];
                threadgroup float tiles[4][3][3][32];
                rows[lid.y][lid.x] = float(lid.x);
                cube[1][lid.y][lid.x] = rows[3u - lid.y][lid.x];
                tiles[lid.y][1][2][lid.x] = cube[1][lid.y][lid.x];
            }
        }
    }
    """

    generated = GLSLCodeGen().generate(crosstl.translator.parse(shader))

    assert "shared float main_rows[4][32];" in generated
    assert "shared float main_tiles[4][3][3][32];" in generated
    assert (
        "main_rows[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = "
        "float(gl_LocalInvocationID.x);"
    ) in generated
    assert (
        "main_cube[1][gl_LocalInvocationID.y][gl_LocalInvocationID.x] = "
        "main_rows[(3u - gl_LocalInvocationID.y)][gl_LocalInvocationID.x];"
    ) in generated
    assert (
        "main_tiles[gl_LocalInvocationID.y][1][2][gl_LocalInvocationID.x] = "
        "main_cube[1][gl_LocalInvocationID.y][gl_LocalInvocationID.x];"
    ) in generated
    # No subscript of these arrays is a sum of the source subscripts.
    assert " + uint(" not in generated and " + int(" not in generated, generated
    assert_glsl_compute_validates_if_available(
        generated,
        tmp_path,
        "shared_arrays_of_arrays",
        spirv_target="spirv1.3",
        validate_spirv=True,
    )


def test_pointer_to_a_shared_array_row_fails_closed():
    # A row of an array of arrays has no flat workgroup-pointer backing.
    shader = """
    shader SharedRowPointer {
        compute {
            layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

            void main() {
                threadgroup float rows[4][32];
                threadgroup float* row = rows[1];
                row[2] = 1.0;
            }
        }
    }
    """

    with pytest.raises(OpenGLWorkgroupPointerError) as error:
        GLSLCodeGen().generate(crosstl.translator.parse(shader))
    assert error.value.reason == "backing-unresolved"
