"""Public CUDA and HIP imports must account for host work outside the shader."""

import warnings

import pytest

import crosstl
from crosstl.backend.CUDA.host_diagnostics import HostRuntimeWarning
from crosstl.backend.import_refusals import CudaImportRefused, HipImportRefused

KERNEL = "__global__ void scale(float* d) { d[threadIdx.x] *= 2.0f; }"
HOST = """
int main() {
    float *d;
    API_malloc(&d, 128);
    scale<<<1, 32>>>(d);
    API_synchronize();
    API_free(d);
    return 0;
}
"""


@pytest.fixture(
    params=[("cu", "cuda", CudaImportRefused), ("hip", "hip", HipImportRefused)]
)
def frontend(request, tmp_path):
    suffix, api, refusal = request.param
    path = tmp_path / ("driver." + suffix)

    def translate(source, backend="cgl", **options):
        path.write_text(
            source.replace("API_malloc", api + "Malloc")
            .replace("API_synchronize", api + "DeviceSynchronize")
            .replace("API_free", api + "Free")
        )
        return crosstl.translate(
            str(path), backend=backend, format_output=False, **options
        )

    return translate, api, refusal


@pytest.mark.parametrize("target", ["cgl", "metal", "opengl"])
def test_mixed_import_reports_host_operations_once(frontend, target):
    translate, api, _ = frontend
    with pytest.warns(HostRuntimeWarning) as caught:
        result = translate(KERNEL + HOST, target)
    assert len(caught) == 1
    diagnostic = caught[0].message.diagnostic
    assert diagnostic.code == f"project.translate.{api}-host-code"
    assert diagnostic.severity == "warning"
    assert "main" in diagnostic.message
    for operation in (
        api + "Malloc",
        api + "DeviceSynchronize",
        api + "Free",
        "scale<<<",
    ):
        assert operation in diagnostic.message
    assert result
    if target == "metal":
        assert "kernel " in result
        assert "main(" not in result


@pytest.mark.parametrize("target", ["cgl", "metal"])
@pytest.mark.parametrize(
    "op", ["API_free(nullptr)", "API_synchronize()", "scale<<<1, 1>>>(nullptr)"]
)
def test_host_only_file_cannot_report_success(frontend, target, op):
    translate, api, refusal = frontend
    with pytest.raises(refusal) as caught:
        translate("int main() {" + op + "; return 0; }", target)
    expected = (
        "scale<<<"
        if "<<<" in op
        else api + ("Free" if "free" in op else "DeviceSynchronize")
    )
    assert expected in str(caught.value)


def test_kernel_and_ordinary_helpers_stay_quiet(frontend):
    translate, api, _ = frontend
    source = f"""
    __device__ float {api}Free(float x) {{ return x + 1.0f; }}
    __global__ void k(float* d) {{ *d = {api}Free(*d); }}
    // int main() {{ {api}DeviceSynchronize(); k<<<1,1>>>(d); }}
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = translate(source)
    assert "@compute" in result


@pytest.mark.parametrize("target", ["cgl", "metal"])
def test_main_without_a_launch_stays_out_of_the_shader(frontend, target):
    translate, api, _ = frontend
    source = KERNEL + "int main() { API_synchronize(); return 0; }"
    with pytest.warns(HostRuntimeWarning, match=api + "DeviceSynchronize"):
        result = translate(source, target)
    if "main(" in result:
        assert target == "cgl"
        assert "@host_function" in result


@pytest.mark.parametrize("target", ["cgl", "metal"])
def test_runtime_status_in_an_ordinary_helper_must_not_become_success(frontend, target):
    translate, api, refusal = frontend
    with pytest.raises(refusal, match=api + "Free"):
        translate("int release(float *d) { return API_free(d); }", target)


def test_nested_wrapper_and_launch_outside_main(frontend):
    translate, api, _ = frontend
    source = KERNEL + """
    void launch(float *d) { scale<<<1,32>>>(d); API_free(d); API_free(d); }
    void run(float *d) { launch(d); }
    """
    with pytest.warns(HostRuntimeWarning) as captured:
        code = translate(source)
    assert code.count("@host_function") == 2
    assert len(captured) == 1
    message = captured[0].message.diagnostic.message
    assert "launch" in message and "scale<<<" in message
    assert message.count(api + "Free()") == 1


def test_device_uses_keep_the_original_typed_refusal(frontend):
    translate, api, refusal = frontend
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(refusal) as caught:
            translate("__global__ void k(float *d) { API_free(d); }")
    assert api + "Free()" in str(caught.value)
    assert "device code" in str(caught.value)


def test_unrelated_user_functions_and_disabled_code_stay_quiet(frontend):
    translate, _, _ = frontend
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        code = translate("""
            #if 0
            int main() { API_synchronize(); }
            #endif
            float hippo(float a) { return a + 1.0f; }
            float cudaScale(float a) { return hippo(a); }
            """)
    assert "cudaScale" in code


def test_ordinary_calls_in_main_do_not_name_runtime_operations(frontend):
    translate, api, _ = frontend
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        code = translate(KERNEL + f"""
            int {api}Free(float x) {{ return 0; }}
            int {api}Frees(float x) {{ return 0; }}
            int main() {{ return {api}Free(0.0f) + {api}Frees(0.0f); }}
            """)
    assert "@compute" in code


def test_driver_status_return_is_a_host_operation(frontend):
    translate, api, refusal = frontend
    name = ("cu" if api == "cuda" else "hip") + "CtxSynchronize"
    with pytest.raises(refusal, match=name):
        translate(f"int main() {{ return {name}(); }}")


def test_host_status_in_mixed_main_never_becomes_a_device_value(frontend):
    translate, api, _ = frontend
    with pytest.warns(HostRuntimeWarning, match=api + "Free") as captured:
        code = translate(
            KERNEL + "int main() { float *d; return API_free(d); }", "metal"
        )
    assert "kernel " in code and "main(" not in code
    assert len(captured) == 1
    assert api + "Success" not in code


def test_launch_dimensions_and_status_wrappers_are_not_runtime_operations(frontend):
    translate, api, _ = frontend
    source = KERNEL + """
    int main() {
        float *d;
        API_malloc(&d, 32 * sizeof(float));
        scale<<<dim3(1), dim3(32)>>>(d);
        CHECK(API_free(d));
        return 0;
    }
    """.replace("CHECK", api.upper() + "_CHECK")
    with pytest.warns(HostRuntimeWarning) as captured:
        translate(source)
    assert len(captured) == 1
    detail = captured[0].message.diagnostic.message
    assert api + "Malloc()" in detail and api + "Free()" in detail
    assert "scale<<<" in detail
    assert all(s not in detail for s in ("dim3", "sizeof", "_CHECK"))
