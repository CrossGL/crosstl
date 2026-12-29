"""Conformance must translate with the source policy the oracle tests."""

import json
from dataclasses import replace

import numpy as np

from . import runner
from .cases import BY_ID, compare


def test_hlsl_denorm_uses_the_flush_profile_without_changing_the_reference(tmp_path):
    case = BY_ID["h_denorm"]
    options = {"binary32_multiplication_profile": "rne-flush"}
    assert case.source_options == options
    artifact, record = runner.translate(case, "glsl", "translated", tmp_path)
    job = json.loads((artifact.parent / "translate.json").read_text())
    assert job["source_options"] == record["sourceOptions"] == options
    assert record["status"] == "translated"
    assert "crosstl_hlsl_product_halve" in artifact.read_text()

    reference, record = runner.translate(case, "hlsl", "reference", tmp_path)
    assert record == {"status": "reference"}
    assert reference.read_bytes() == case.src.read_bytes()


def test_hlsl_denorm_requires_signed_zero_on_input_and_result_underflow():
    case = BY_ID["h_denorm"]
    assert case.readings == {"A": True, "B": False}
    assert case.compare == "bits"
    # An input subnormal, a normal whose product is subnormal, and a normal control.
    words = np.array([0x80000002, 0x00800000, 0xC0000000], np.uint32)
    case = replace(case, inputs=words.view(np.float32), out_count=3, threads=3)
    expected = np.array([0x80000000, 0, 0xBF800000], np.uint32)
    assert compare(case, expected.tobytes())[0]
    for index, wrong in ((0, 0), (0, 0x80000001), (1, 0x00400000), (2, 0)):
        changed = expected.copy()
        changed[index] = wrong
        ok, detail = compare(case, changed.tobytes())
        assert not ok and detail["first_index"] == index


def test_source_policy_and_dispatch_size_reach_the_same_job(tmp_path, monkeypatch):
    case = replace(
        BY_ID["m_fmin_nan"],
        source_options={"binary32_multiplication_profile": "rne-flush"},
        group=32,
    )
    expected = {**case.source_options, "threadgroup_size": [32, 1, 1]}

    def refuse(job, path, timeout):
        assert job["source_options"] == expected
        return {"status": "refused"}

    monkeypatch.setattr(runner, "isolated", refuse)
    _, record = runner.translate(case, "spirv", "translated", tmp_path)
    assert record == {"status": "refused", "sourceOptions": expected}
    assert "threadgroup_size" not in case.source_options


def test_default_translation_has_no_policy_override(tmp_path, monkeypatch):
    def translate(job, path, timeout):
        assert "source_options" not in job
        return {"status": "translated"}

    monkeypatch.setattr(runner, "isolated", translate)
    case = replace(BY_ID["h_denorm"], source_options={})
    _, record = runner.translate(case, "spirv", "translated", tmp_path)
    assert record == {"status": "translated"}


def test_cuda_denorm_uses_gradual_products_and_the_host_dispatch_size(tmp_path):
    case = BY_ID["u_denorm"]
    profile = {"binary32_multiplication_profile": "rne-gradual"}
    options = {**profile, "threadgroup_size": [case.group, 1, 1]}
    for target in ("hlsl", "metal"):
        artifact, record = runner.translate(case, target, "translated", tmp_path)
        job = json.loads((artifact.parent / "translate.json").read_text())
        assert job["source_options"] == record["sourceOptions"] == options
        assert record["status"] == "translated"
        assert "crosstl_halve_bits_" in artifact.read_text()
    assert case.source_options == profile


def test_cuda_denorm_rounds_tiny_products_to_even_without_flushing():
    case = BY_ID["u_denorm"]
    assert case.compare == "bits"
    # Signed underflow, the odd and even ties, and the carry into the first normal.
    inputs = np.array([0x80000001, 3, 5, 0x00800000, 0x00FFFFFF], np.uint32)
    case = replace(case, inputs=inputs.view(np.float32), out_count=5, threads=5)
    expected = np.array([0x80000000, 2, 2, 0x00400000, 0x00800000], np.uint32)
    assert compare(case, expected.tobytes())[0]
    for index in range(expected.size):
        changed = expected.copy()
        changed[index] = 0
        ok, detail = compare(case, changed.tobytes())
        assert not ok and detail["first_index"] == index
