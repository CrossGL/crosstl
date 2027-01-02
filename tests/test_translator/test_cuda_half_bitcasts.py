"""Read CUDA and HIP half operands on a native device without a numeric conversion."""

import json
import os
import struct
import sys

import pytest

import crosstl
from tests.test_translator.test_fused_math import _dispatch
from tests.test_translator.test_half_bitcast_identity import REQUIRE_ENV
from tests.test_translator.test_half_reinterpretations import SOURCES


@pytest.mark.parametrize(
    "suffix, metal_entry", [(".cu", "kernel_read_bits"), (".hip", "read_bits")]
)
def test_raw_half_casts_execute(tmp_path, suffix, metal_entry):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for native bitcast controls")
    target = {"darwin": "metal", "linux": "opengl", "win32": "directx"}[sys.platform]
    path = tmp_path / ("raw" + suffix)
    # Use the native dispatcher's reflected buffer names on every backend.
    path.write_text(SOURCES[suffix].replace("src", "values").replace("dst", "results"))
    code = crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": (1, 1, 1)},
    )
    for start in (0, 32768):
        page = tmp_path / str(start)
        page.mkdir()
        guard = 0xDECAFBAD
        words = [low | ((65535 - low) << 16) for low in range(start, start + 32768)]
        expected = [guard]
        for word in words:
            lo, hi = struct.unpack("<Hh", struct.pack("<I", word))
            expected.extend((lo, hi & 0xFFFFFFFF))
        expected.append(guard)
        actual, evidence = _dispatch(
            page,
            target,
            code,
            [(word,) for word in words],
            len(expected),
            entry=metal_entry if target == "metal" else None,
            initial_output=[guard] * len(expected),
        )
        (page / "evidence.json").write_text(json.dumps(evidence, indent=2))
        assert actual == expected
