"""A generic parameter deduced from a pointer argument keeps its address space.

The corpus unit ``AAPLMeshRenderer.metal`` passes ``constant`` light buffers
and ``constant`` index buffers to a template whose parameters are the whole
pointer types. Deduction dropped the address space, so the specialized helper
declared bare pointer parameters and the Metal compiler rejected them.
"""

import crosstl


def translate_metal(tmp_path, source):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), "metal", format_output=False)


def test_generic_parameters_deduced_from_constant_pointers(tmp_path):
    generated = translate_metal(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
struct Light { float intensity; };
struct Params {
    constant Light* lights [[id(0)]];
    constant uchar* indices [[id(1)]];
};
template <typename LightArray, typename IndexArray>
static float pick(LightArray lights, IndexArray indices) {
    return lights[indices[0]].intensity;
}
fragment float4 main_fragment(constant Params& params [[buffer(0)]]) {
    constant uchar* indices = params.indices + 1;
    return float4(pick(params.lights, indices));
}
""",
    )

    assert "constant Light* lights, constant uchar* indices" in generated
    assert "Light* lights" not in generated.replace("constant Light* lights", "")
    assert "uchar* indices" not in generated.replace("constant uchar* indices", "")


def test_generic_parameter_deduced_from_a_device_pointer_local(tmp_path):
    generated = translate_metal(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
template <typename Array>
static float pick(Array values) { return values[0]; }
kernel void main_kernel(device float* values [[buffer(0)]],
                        device float* out [[buffer(1)]]) {
    device float* shifted = values + 1;
    out[0] = pick(shifted);
}
""",
    )

    assert "device float* values" in generated
    assert "pick_device_float(shifted)" in generated


def test_generic_parameter_deduced_from_a_thread_pointer_local(tmp_path):
    generated = translate_metal(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
template <typename Array>
static float pick(Array values) { return values[0]; }
kernel void main_kernel(device float* out [[buffer(0)]]) {
    float local[2] = {1.0f, 2.0f};
    thread float* local_ptr = local;
    out[0] = pick(local_ptr);
}
""",
    )

    assert "thread float* values" in generated
    assert "pick_thread_float(local_ptr)" in generated
