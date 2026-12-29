"""Complete storage records on PoCL and an independent OpenGL ES context."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, gles_from_opencl
from tools.coverage import gles_opencl_buffers as records
from tools.coverage import pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("opencl", "gles"), ("gles", "opencl"))
FIELDS = {
    "vec4": (".x", ".y", ".z", ".w"),
    "Pair": (".a", ".b"),
    "Frame": (".p.a", ".p.b", ".w"),
    "Bins": (".v[0]", ".v[1]", ".v[2]", ".n"),
}


def _features(source, target):
    for name, group in records.GROUPS.items():
        feature = Feature(source, "resource", name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_complete_storage_record_requires_the_original_layout(source, target):
    host = execution.DIRECT_PAIRS[source, target]
    layout = records.es if source == "gles" else records.kernel
    for feature, partner in _features(source, target):
        name = feature.name
        assert host.matches(feature, partner)
        assert not host.matches(feature, replace(partner, group="OpIMul"))
        assert not host.matches(feature, replace(partner, category="compute"))
        assert not host.matches(feature, replace(partner, stage="fragment"))
        native = probes.build(feature, source).source
        assert layout(native, name, native=True)
        row = Result(
            feature,
            "pair",
            "supported",
            sources=(native, "other"),
            into=target,
            direct=DirectCompute(feature, native),
        )
        assert host.accepts(row)
        assert not host.accepts(replace(row, direct=None))
        assert not host.accepts(replace(row, sources=(native + "\n", "other")))
        bad = [
            native.replace("outp[i]", "outp[i + 2u]"),
            native.replace("uint i =", "uint i = 1u +"),
            native.replace("outp[i]", "outp[0]"),
        ]
        if name == "struct-array-buffer":
            bad.extend(
                (
                    native.replace("& 1", "& 2"),
                    native.replace(".v[k]", ".v[k + 1]"),
                    native.replace(".v[0]", ".v[3]"),
                    native.replace("v[3];", "v[4];"),
                    native.replace("outp[i].n =", "k += 1; outp[i].n ="),
                )
            )
        for shader in bad:
            assert shader != native
            assert not layout(shader, name, native=True)

        data, expected = records.samples(name, from_es=source == "gles")
        words = expected.tolist()
        width = records.LAYOUTS[name].words
        if source == "gles" and name == "struct-buffer-metal-vector":
            width = 8
        assert len(words) == 64 * width
        assert all(len(a) == 64 for a in data)

        def valid():
            if source == "opencl":
                return gles_from_opencl._expected(feature, words)
            return not host._unverified(row, {"version": "ES", "words": words})

        assert valid()
        for index in range(63 * width, 64 * width):
            words[index] ^= 1
            assert not valid()
            words[index] ^= 1
        words.pop()
        assert not valid()


def test_storage_word_extremes():
    data, words = records.samples("integer-buffer")
    assert words[:2].view("int32").tolist() == [-2147483635, 2147483645]
    for value, bits in zip(data[0].tolist(), words.tolist()):
        old = value * 3 - 7
        assert -(2**31) <= old * 5 + value < 2**31
        assert bits == (old * 5 + value) % (2**32)
    data, words = records.samples("unsigned-buffer")
    for value, bits in zip(data[0].tolist(), words.tolist()):
        assert bits == ((value % (2**32) * 3 - 5) % (2**32)) // 2
    _, words = records.samples("read-only-buffer")
    assert words[:4].tolist() == [0, 0x80000000, 0x00800000, 0xFF7FFFFF]


def test_float3_addresses_are_selected_by_the_source_language():
    import numpy as np

    words = np.arange(64 * 8, dtype=np.uint32)
    projected = records.triples.defined(words)
    assert projected[:8].tolist() == [0, 1, 2, 4, 8, 9, 10, 12]
    assert projected[-1] == 508
    for name in records.triples.NAMES:
        for es in (True, False):
            width = 4 if es and name == "struct-buffer-packing" else 8
            _, initial = gles_from_opencl._inputs(("fin",), name, from_es=es)
            assert len(initial) == width * 64 + 8
            _, expected = records.samples(name, from_es=es)
            if es and width == 8:
                pad = expected.reshape(64, 8)[:, (3, 5, 6, 7)]
                assert np.all(pad == execution._UNWRITTEN)
            else:
                assert len(expected) == 64 * 4


def _triple_controls(row):
    source, program = row.sources

    def changed(text):
        assert text != program
        return replace(row, sources=(source, text))

    def store(statement):
        return changed(program.rstrip()[:-1] + statement + "\n}\n")

    guard = execution._BROKEN["memory-corruption"]
    if row.into == "gles":
        # The raw buffer has eight words per source struct. Only four are
        # defined. The scalar at offset four follows the padded vector.
        for word, offset in enumerate((0, 1, 2, 4)):
            yield store(f"outp[((uint(i) * 8u) + {offset}u)] = 77u;"), f"Word {word}:"
        yield changed(program.replace("uint(i)", "uint(i + 1u)")), guard
        yield changed(program.replace(" * 8u", " * 4u")), "unverified"
        yield changed(program.replace(" + 4u)", " + 8u)")), "unverified"
    else:
        fields = [".a.x", ".a.y", ".a.z", ".b"]
        if row.feature.name == "struct-buffer-metal-vector":
            fields = fields[:3] + [".pad0", ".b", ".pad1", ".pad2", ".pad3"]
        for word, field in enumerate(fields):
            yield store(f"b1[i]{field} = 77.0f;"), f"Word {word}:"
        yield changed(program.replace("b1[i]", "b1[i + 1u]")), guard
        yield (
            changed(program.replace("cgl_packed_float3 a;", "float3 a;")),
            "unverified",
        )


def _controls(row):
    source, program = row.sources
    layout = records.LAYOUTS[row.feature.name]
    es = row.into == "gles"
    out = "outp[i]" if es else f"b{len(layout.inputs)}[i]"

    def changed(text):
        assert text != program
        return replace(row, sources=(source, text))

    def store(statement):
        return changed(program.rstrip()[:-1] + statement + "\n}\n")

    fields = FIELDS.get(layout.output, ("",))
    assert len(fields) == layout.words
    for index, field in enumerate(fields):
        literal = "77.0" if es else "77.0f"
        if layout.output == "uint":
            literal = "77u"
        if layout.output == "int" or field == ".n":
            literal = "77"
        yield store(f"{out}{field} = {literal};"), f"Word {index}:"
    guard = execution._BROKEN["memory-corruption"]
    yield changed(program.replace(out, out.replace("i", "i + 1u"))), guard
    if row.feature.name != "read-only-buffer":
        first = layout.inputs[0] if es else "b0"
        literal = "0" if layout.inputs[0] == "iin" else "0.0f"
        yield store(f"{first}[i] = {literal};"), guard
    # Check every generated layout before launch. Exercise the driver's
    # rejection paths with one single-input and one two-input structure.
    unknown = changed(program.replace(out, out.replace("i", "i + 2u")))
    check = records.es if es else records.kernel
    assert not check(unknown.sources[1], row.feature.name, native=False)
    exercise = layout.output in {"Frame", "Bins"}
    if es:
        rebound = changed(program.replace("binding = 0", "binding = 3"))
        assert records.es(rebound.sources[1], row.feature.name, native=False) is False
        if exercise:
            yield rebound, execution.REBOUND
    if exercise:
        yield unknown, "unverified"


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
@pytest.mark.parametrize("triples", (True, False))
def test_both_devices_check_all_storage_fields_guards_and_bindings(triples):
    rows = []
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            if (feature.name in records.triples.NAMES) != triples:
                continue
            probe = probes.build(feature, source)
            assert validators.validate(
                source, probe.source, "compute", probe.entry
            ).accepted
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row) and row.sources[0] == probe.source, row
            rows.append((row, ""))
            rows.extend(_triple_controls(row) if triples else _controls(row))

    devices = gles_from_opencl.DEVICES
    results, used = execution.run([row for row, _ in rows], ",".join(devices))
    assert set(used) == set(devices)
    assert len(results) == len(rows)
    for (row, message), result in zip(rows, results):
        assert result.sources == row.sources
        if message == "unverified":
            assert not result.runtime and message in result.unrun, result
            continue
        expected = devices if row.into == "gles" else devices[::-1]
        assert result.runtime == "-to-".join(expected), result
        if message:
            assert result.outcome == "wrong" and message in result.detail, result
        else:
            assert result.outcome == "supported", result
