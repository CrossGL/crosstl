"""Print the pin of every FFT unit of one shard: python pins.py ROOT TARGET SHARD COUNT."""

import hashlib
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
from crosstl.project import translate_project
from demos.integrations.mlx.portable_host import fft_packages
from demos.integrations.mlx.tests.kernels import fft_model as model

root, target = Path(sys.argv[1]).resolve(), sys.argv[2]


def pin(unit):
    with tempfile.TemporaryDirectory(prefix=".cur-fft-", dir=root) as path:
        out = str(Path(path).relative_to(root) / "out")
        config = fft_packages.signature_config(
            root, out, target, model.UNITS[unit]["info"]
        )
        report = translate_project(config, format_output=False).to_json()
        (artifact,) = report["artifacts"]
        assert artifact["status"] == "translated", (unit, report["diagnostics"][:1])
        data = (root / artifact["path"]).read_bytes()
        assert artifact["generatedHash"]["value"] == hashlib.sha256(data).hexdigest()
        return f"{unit}={hashlib.sha256(data).hexdigest()}:{len(data)}"


if __name__ == "__main__":
    units = list(model.UNITS)[int(sys.argv[3]) :: int(sys.argv[4])]
    with ProcessPoolExecutor(4) as pool:
        pins = list(pool.map(pin, units))
    # An annotation holds 4,096 characters.
    for start in range(0, len(pins), 24):
        print(
            f"::notice title=pins {target} {sys.argv[3]} {start}::"
            + " ".join(pins[start : start + 24])
        )
