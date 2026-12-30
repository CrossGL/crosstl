"""Direct ES uniform blocks and OpenCL arguments must agree on every upload."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, gles_from_opencl
from tools.coverage import gles_opencl_uniforms as uniforms
from tools.coverage import pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("opencl", "gles"), ("gles", "opencl"))


def _features(source, target):
    for name, group in uniforms.GROUPS.items():
        feature = Feature(source, "resource", name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_require_exact_inputs_and_all_four_complete_reference_readbacks(source, target):
    host = execution.DIRECT_PAIRS[source, target]
    from_es = source == "gles"
    layout = uniforms.layout.es if from_es else uniforms.layout.kernel
    for feature, partner in _features(source, target):
        name = feature.name
        assert host.matches(feature, partner)
        assert not host.matches(feature, replace(partner, stage="vertex"))
        assert not host.matches(feature, replace(partner, group="StorageBuffer"))
        program = probes.build(feature, source).source
        assert layout(program, name, native=True)
        assert not layout(program.replace("outp[i]", "outp[0]"), name, native=True)
        assert not layout(program.replace("outp[i]", "outp[i + 2u]"), name, native=True)
        row = Result(
            feature,
            "pair",
            "supported",
            sources=(program, "other"),
            into=target,
            direct=DirectCompute(feature, program),
        )
        assert host.accepts(row)
        assert not host.accepts(replace(row, direct=None))
        assert not host.accepts(replace(row, sources=(program + "\n", "other")))
        data, initial, args, blocks, expected = uniforms.samples(name, from_es)
        assert all(len(values) == 64 for values in data)
        assert len(initial) == 72
        assert len(args) == len(set(args)) == len(blocks) == len(set(blocks)) == 4
        assert len({tuple(words) for words in expected.reshape(4, 64)}) == 4
        words = expected.tolist()

        def valid():
            if from_es:
                return not host._unverified(row, {"words": words, "version": "ES"})
            return gles_from_opencl._expected(feature, words)

        assert valid()
        for index in (0, 64, 128, 255):
            words[index] ^= 1
            assert not valid()
            words[index] ^= 1
        del words[192:]
        assert not valid()


def test_scalar_and_vector_uploads_follow_the_original_abi():
    import struct

    for es in (False, True):
        _, _, arguments, blocks, _ = uniforms.samples("uniform-buffer", es)
        for value, block in zip(arguments, blocks):
            assert len(value) == 4 and len(block) == 16 and value == block[:4]
        _, _, arguments, blocks, _ = uniforms.samples("uniform-vector-packing", es)
        assert arguments == blocks
        assert len(arguments[0]) == (16 if es else 32)
        assert struct.unpack_from("<f", arguments[0], 12 if es else 16)[0] == 1.25
        _, _, signed, _blocks, _ = uniforms.samples("uniform-integer-vector", es)
        assert len({word >> 24 for word in struct.unpack_from("<4i", signed[0])}) == 4
        _, _, flags, _, _ = uniforms.samples("uniform-bool", es)
        assert {struct.unpack("<I4xI", arg[:12]) for arg in flags} == {
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
        }
        for key in ("uniform-buffer", "uniform-array"):
            slot = uniforms.layout.binding(key, es)
            assert slot == (3 if es or key == "uniform-array" else 2)


def test_helpers_cannot_change_storage_bounds_or_inject_hidden_bindings():
    feature = Feature(
        "gles",
        "resource",
        "uniform-in-helper",
        None,
        group=uniforms.GROUPS["uniform-in-helper"],
    )
    source = probes.build(feature, "gles").source
    for changed in (
        source.replace("return x", "return outp[65] + x"),
        source.replace("return x", "return iin[64] + x"),
        source.replace("void main()", "uniform float more;\nvoid main()"),
        source.replace("void main()", "#define i 0\nvoid main()"),
        source.replace("local_size_x = 1", "local_size_x = 2"),
    ):
        assert changed != source
        assert uniforms.layout.es(changed, feature.name, native=True) is None


def _corruption(name, program, es):
    # The changed Boolean only affects the final two uploads. A dynamic
    # array access forced to zero first differs on the second lane.
    if name == "uniform-bool":
        return (
            program.replace("b1 != 0u", "b1 > 1u").replace("b1) != 0", "b1) > 1"),
            "Word 128:",
        )
    if name in {"uniform-array", "uniform-struct-array", "uniform-vector-array"}:
        return program.replace("[k]", "[0]"), "Word 1:"
    if name == "uniform-buffer":
        operand = " * scale" if es else " * Params_values.scale"
        return program.replace(operand, " * 1.0" if es else " * 1.0f"), "Word 0:"
    old, new = {
        "uniform-cbuffer-vector": ("b.z", "b.x"),
        "uniform-in-helper": (" * 2.0", " * 3.0"),
        "uniform-integer": (".n2", ".n3"),
        "uniform-integer-vector": ("v.w", "v.x"),
        "uniform-members": (".w3", ".w2"),
        "uniform-metal-vector": (".a.z", ".a.x"),
        "uniform-std140-array": (".e[1]", ".e[0]"),
        "uniform-std140-vector": ("b.z", "b.x"),
        "uniform-struct": (".tint.w", ".tint.x"),
        "uniform-struct-copy": (".color.w", ".color.y"),
        "uniform-unsigned": (".u0", ".u1"),
        "uniform-vector": ("t.z", "t.x"),
        "uniform-vector-packing": (".a.y", ".a.z"),
    }[name]
    return program.replace(old, new), "Word 0:"


def _cases(row):
    source, target = row.sources
    name = row.feature.name
    es = row.into == "gles"

    def modified(text):
        assert text != target
        return replace(row, sources=(source, text))

    yield row, ""
    text, detail = _corruption(name, target, es)
    yield modified(text), detail
    if name == "uniform-vector-packing" and es:
        # A constant invalid index is rejected at link time. A dynamic
        # one links but cannot be proven safe for dispatch.
        outside = target.replace("registers[1].x", "registers[2].x")
        assert uniforms.layout.es(outside, name, native=False) is None
        yield modified(outside), execution.REJECTED
        dynamic = target.replace(
            "registers[1].x", "registers[int(crossgl_cbuffer_registers[0].x)].x"
        )
        yield modified(dynamic), "unverified"
    if name == "uniform-array":
        yield modified(target.replace("& 3", "& 7")), "unverified"
    if name != "uniform-buffer":
        return
    out = "outp" if es else "b1"
    inp = "fin" if es else "b0"
    guard = execution._BROKEN["memory-corruption"]
    yield modified(target.replace(out + "[i]", out + "[i + 1u]")), guard
    yield modified(target.rstrip()[:-1] + f"{inp}[i] = 0.0f;\n}}"), guard
    if es:
        yield modified(target.replace("binding = 2", "binding = 4")), execution.REBOUND
        yield (
            modified(target.replace("float scale;", "float scale; vec4 extra;")),
            execution.REBOUND,
        )
    else:
        yield (
            modified(target.replace("float scale;", "float scale; float extra;")),
            "unverified",
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_device_uniform_members_and_constant_bindings():
    cases = []
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            probe = probes.build(feature, source)
            assert validators.validate(
                source, probe.source, "compute", probe.entry
            ).accepted
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row) and row.sources[0] == probe.source
            cases.extend(_cases(row))
    devices = gles_from_opencl.DEVICES
    results, used = execution.run([row for row, _ in cases], ",".join(devices))
    assert len(results) == len(cases)
    assert set(used) == set(devices)
    for (row, marker), result in zip(cases, results):
        assert result.sources == row.sources
        if marker == "unverified":
            assert not result.runtime and marker in result.unrun, result
            continue
        expected = devices if row.into == "gles" else devices[::-1]
        assert result.runtime == "-to-".join(expected), result
        if marker:
            assert result.outcome == "wrong" and marker in result.detail, result
        else:
            assert result.outcome == "supported", result
