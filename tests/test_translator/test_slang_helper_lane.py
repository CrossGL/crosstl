"""CrossGL's gl_HelperInvocation reaches Slang as the IsHelperLane() intrinsic."""

import pytest

import crosstl.translator
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from tools.coverage import validators

HELPER_READ = """
shader HelperRead {
    fragment {
        bool probe() { return gl_HelperInvocation; }
        vec4 main(vec4 color @ COLOR0) @ gl_FragColor {
            bool helper = gl_HelperInvocation;
            return (helper || probe()) ? vec4(0.0) : color;
        }
    }
}
"""


def generate(code):
    return SlangCodeGen().generate(crosstl.translator.parse(code))


def test_slang_helper_invocation_reads_lower_to_is_helper_lane():
    slang = generate(HELPER_READ)

    assert "return IsHelperLane();" in slang
    assert "bool helper = IsHelperLane();" in slang
    assert "gl_HelperInvocation" not in slang


def test_slang_local_named_gl_helper_invocation_is_left_alone():
    slang = generate("""
        shader HelperShadow {
            fragment {
                vec4 main(vec4 color @ COLOR0) @ gl_FragColor {
                    bool gl_HelperInvocation = false;
                    return gl_HelperInvocation ? vec4(0.0) : color;
                }
            }
        }
    """)

    assert "bool gl_HelperInvocation = false;" in slang
    assert "IsHelperLane" not in slang


def test_slang_local_gl_helper_invocation_does_not_shadow_other_functions():
    slang = generate("""
        shader HelperShadow {
            fragment {
                bool flag() {
                    bool gl_HelperInvocation = true;
                    return gl_HelperInvocation;
                }
                vec4 main(vec4 color @ COLOR0) @ gl_FragColor {
                    bool helper = gl_HelperInvocation;
                    return (helper || flag()) ? vec4(0.0) : color;
                }
            }
        }
    """)

    assert "return gl_HelperInvocation;" in slang
    assert "bool helper = IsHelperLane();" in slang


VERTEX_HELPER_READ = """
shader Probe {
    vertex {
        vec4 main(vec3 position @ POSITION) @ gl_Position {
            return vec4(position, gl_HelperInvocation ? 0.0 : 1.0);
        }
    }
}
"""

COMPUTE_HELPER_READ = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* o;
        void main(uvec3 gid @ gl_GlobalInvocationID) {
            o[gid.x] = gl_HelperInvocation ? 1u : 0u;
        }
    }
}
"""


@pytest.mark.parametrize(
    "stage, code",
    [("vertex", VERTEX_HELPER_READ), ("compute", COMPUTE_HELPER_READ)],
)
def test_slang_refuses_gl_helper_invocation_outside_fragment_stages(stage, code):
    with pytest.raises(
        SlangLoweringRefused,
        match=f"IsHelperLane\\(\\) only in a fragment stage, not in a {stage} entry",
    ):
        generate(code)


def test_slang_refuses_unmapped_builtin_semantic():
    with pytest.raises(
        SlangLoweringRefused,
        match="Slang has no system value for the built-in @gl_NumSamples",
    ):
        generate("""
            shader Probe {
                struct FragmentInput {
                    vec2 uv;
                    int samples @ gl_NumSamples;
                }
                fragment {
                    void main(FragmentInput input) {}
                }
            }
        """)


def test_slang_refuses_helper_invocation_member_of_a_returned_structure():
    # The structure is also a stage output, so its member cannot become a local read from IsHelperLane().
    with pytest.raises(
        SlangLoweringRefused,
        match="Slang has no system value for the built-in @gl_HelperInvocation",
    ):
        generate("""
            shader Probe {
                struct FragmentInput {
                    vec2 uv;
                    bool helper @ gl_HelperInvocation;
                }
                fragment {
                    FragmentInput main(FragmentInput input) { return input; }
                }
            }
        """)


def test_slang_takes_the_vertex_index_as_an_entry_parameter():
    slang = generate("""
        shader Probe {
            vertex {
                vec4 main(vec3 position @ POSITION, int index @ gl_VertexIndex)
                    @ gl_Position {
                    return vec4(position, float(index));
                }
            }
        }
    """)
    # Direct3D's SV_VertexID counts from 0, and Vulkan's index starts at the base vertex.
    assert "int index : SV_VulkanVertexID" in slang
    if validators.available("slang"):
        verdict = validators.validate("slang", slang, "vertex")
        assert verdict.accepted, verdict.log


def test_slang_keeps_workgroup_count_entry_parameter():
    slang = generate("""
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uint* o;
                void main(uvec3 gid @ gl_GlobalInvocationID, uvec3 groups @ gl_NumWorkGroups) {
                    o[gid.x] = groups.x;
                }
            }
        }
    """)

    assert "uint3 groups = WorkgroupCount();" in slang
    assert "gl_NumWorkGroups" not in slang


def test_slang_binds_helper_invocation_entry_parameter_from_is_helper_lane():
    slang = generate("""
        shader Probe {
            fragment {
                vec4 main(vec2 uv @ TEXCOORD0, bool helper @ gl_HelperInvocation)
                    @ gl_FragColor {
                    return vec4(uv, helper ? 1.0 : 0.0, 1.0);
                }
            }
        }
    """)

    assert "float4 main(float2 uv : TEXCOORD0) : SV_Target" in slang
    assert "bool helper = IsHelperLane();" in slang
    assert "gl_HelperInvocation" not in slang


def test_slang_refuses_helper_invocation_entry_parameter_outside_fragment():
    with pytest.raises(
        SlangLoweringRefused,
        match="gl_HelperInvocation parameter 'helper' of a vertex entry point",
    ):
        generate("""
            shader Probe {
                vertex {
                    vec4 main(vec3 position @ POSITION, bool helper @ gl_HelperInvocation)
                        @ gl_Position {
                        return vec4(position, helper ? 0.0 : 1.0);
                    }
                }
            }
        """)
