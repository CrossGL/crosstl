"""Cache translated MLX Stockham, Rader, Bluestein, four-step and twiddle-table FFT entries, one per fft.cpp pipeline.

Each entry is the pinned ``fft.metal`` ``fft``, ``rader_fft``, ``bluestein_fft`` or ``four_step_fft``
kernel at one threadgroup memory size and input/output type pair (and, for
``four_step_fft``, one pass), with the function constants
fft.cpp sets for one transform size and direction frozen into it, at
fft.cpp's ``(1, threadgroup_batch_size, threads_per_fft)`` threadgroups.
The host names it by fft.cpp's pipeline hash name (``fft_layout``). OpenGL
translation receives the subscript ranges the host's launch bounds prove.
Run as a module, it translates entries into a host package directory's
cache ahead of execution, several processes at a time.
"""

import hashlib
import re
import sys
from pathlib import Path

from crosstl.project import ProjectConfig
from demos.integrations.mlx.portable_host import fft_layout as layout
from demos.integrations.mlx.portable_host.matmul_packages import (
    TranslatedEntryCache,
    build_record,
    cli,
    run_builds,
)
from demos.integrations.mlx.portable_host.prepare import COMMIT

# The directory under a host package root that HostRuntime caches entries in.
CACHE_DIRECTORY = "fft"


def project_config(root, output_dir, target, entry):
    """One frozen fft.metal entry with the host's proven subscript ranges."""
    return signature_config(root, output_dir, target, layout.signature(entry))


def signature_config(root, output_dir, target, info):
    """``project_config`` for the launch a ``fft_layout.signature`` describes."""
    source = info["source"]
    opengl = target == "opengl"
    # Direct3D lets sin and cos be off by 0.0008, more than a twiddle factor can be for mlx's test tolerances.
    accurate_twiddles = (
        {"binary32_trigonometric_accuracy_profile": "portable"}
        if target == "directx"
        else {}
    )
    # generate_bluestein_twiddles is no template, so no host-named
    # instantiation carries its threadgroup.
    workgroup = (
        {"workgroup_size": tuple(info["workgroupSize"])}
        if info["kind"] == "twiddles"
        else {
            "entry_workgroup_size_rules": {
                layout.SOURCE: {source: list(info["workgroupSize"])}
            }
        }
    )
    return ProjectConfig(
        root=root,
        source_roots=("mlx/backend/metal/kernels",),
        include_patterns=(layout.SOURCE,),
        include_dirs=(".",),
        targets=(target,),
        output_dir=output_dir,
        entry_points={layout.SOURCE: (source,)},
        **workgroup,
        specialization_constants=dict(info["constants"]),
        freeze_specialization_constants=True,
        index_range_assertions=(
            layout.signature_index_assertions(info) if opengl else ()
        ),
        workgroup_access_assertions=(
            layout.signature_workgroup_assertions(info) if opengl else ()
        ),
        source_options={
            "metal": {
                "preserve_resource_origins": True,
                "max_template_specializations": 4096,
                "max_template_materialization_work": 2097152,
                **accurate_twiddles,
            }
        },
    )


def _recipe_hashes():
    here = Path(__file__)
    return {
        "recipeHash": hashlib.sha256(here.read_bytes()).hexdigest(),
        "layoutHash": (
            hashlib.sha256(here.with_name("fft_layout.py").read_bytes()).hexdigest()
        ),
    }


class FftPackageCache(TranslatedEntryCache):
    LABEL = "FFT"
    SOURCE = layout.SOURCE
    PREFIX = "fft"

    def signature(self, entry):
        return layout.signature(entry)

    def source_entry(self, entry):
        return layout.source_entry(entry)

    def translation_replay(self, entry, payload):
        """Use the host pipeline name, including length and direction, before the worker clips the error."""
        artifacts = payload["artifacts"]
        diagnostics = payload["diagnostics"]
        errors = [d for d in diagnostics if d.get("severity") == "error"]
        if (
            payload["summary"]["failedCount"] != 1
            or len(artifacts) != 1
            or len(errors) != 1
        ):
            return ""
        artifact, error = artifacts[0], errors[0]
        message = error.get("message")
        code = error.get("code")
        if (
            artifact.get("status") != "failed"
            or artifact.get("source") != layout.SOURCE
            or (artifact.get("entryPoint") or {}).get("source")
            != self.source_entry(entry)
            or any(d.get("target") not in (None, self.target) for d in diagnostics)
            or any(
                record.get("sourceBackend") != "metal"
                or record.get("target") != self.target
                for record in (artifact, error)
            )
            or not isinstance(message, str)
            or not message.strip()
            or message.rstrip().endswith(("...", "…"))
            or artifact.get("error") != message
            or not isinstance(code, str)
            or not re.fullmatch(
                rf"project\.translate\.{self.target}-[a-z0-9-]{{1,64}}", code
            )
        ):
            return ""
        # The native worker retains the first exception line. Keep paths and the
        # verbatim diagnostics in the full stderr trace, outside the command.
        replay = (
            f"{code} with MLX {COMMIT}. Reproduce with "
            f"`python -m demos.integrations.mlx.portable_host.fft_packages "
            f"--mlx-root mlx-upstream --packages .mlx-fft-repro --target {self.target} "
            f"--entry {entry} --jobs 1`.\n"
        )
        # Leave room for the native exception prefix in the worker's 400-character record.
        return replay if len(replay) <= 330 else ""

    def workgroup_size(self, entry):
        return layout.workgroup_size(entry)

    def translated_workgroup_size(self, entry, artifact):
        # The plain twiddle kernel records the project's workgroup size, and
        # its Metal artifact none, since Metal takes the size from the
        # dispatch.
        execution = artifact.get("execution")
        if layout.signature(entry)["kind"] == "twiddles":
            if execution is None:
                return list(self.workgroup_size(entry))
            if execution["sourceEntryPoints"] != [entry]:
                raise ValueError("FFT twiddle translation selected another entry")
            return execution["workgroupSize"]
        return super().translated_workgroup_size(entry, artifact)

    def project_config(self, output_dir, entry):
        return project_config(self.root, output_dir, self.target, entry)

    def recipe_hashes(self):
        return _recipe_hashes()


def _build_one(root, packages, target, entry):
    cache = FftPackageCache(root, Path(packages) / CACHE_DIRECTORY, target)
    return build_record(cache, entry)


def build_entries(root, packages, target, entries, jobs):
    """Translate ``entries`` into ``packages``' cache, ``jobs`` at a time."""
    return run_builds(
        _build_one,
        layout.signature,
        "FFT",
        root,
        Path(packages).resolve(),
        target,
        entries,
        jobs,
    )


# Both directions of each transform: (inverse, input type, output type).
DIRECTIONS = (
    (False, "float2", "float2"),
    (True, "float2", "float2"),
    (False, "float", "float2"),
    (True, "float2", "float"),
)


def verification_entries():
    """Both directions of every transform kind at two Stockham sizes, one
    Rader size and one Bluestein size, and at a Stockham size whose
    threadgroups pass the 64-thread z limit of Direct3D and OpenGL; and both
    passes of the four-step transforms of 8,192 points and of 2**23 points,
    whose 4,096- and 2,048-point passes also pass that limit; and Bluestein's
    twiddle-table kernel with both directions of the transforms that read it."""
    single = [
        layout.entry_name(n, *direction)
        for n in (8, 100, 17, 47, 1024)
        for direction in DIRECTIONS
    ]
    four_step = [
        name
        for n in (1 << 13, 1 << 23)
        for direction in DIRECTIONS
        for name in layout.four_step_entry_names(n, *direction)
    ]
    # Bluestein's twiddle table and both directions that read it.
    twiddle_table = [
        layout.TWIDDLE_ENTRY,
        *(
            layout.entry_name(1031, inverse, "float2", "float2", True)
            for inverse in (False, True)
        ),
    ]
    return single + four_step + twiddle_table


def main(argv=None):
    """Translate fft.metal entries into a host package directory's cache."""
    argv = list(sys.argv[1:] if argv is None else argv)
    return cli(argv, __doc__, build_entries, verification_entries)


if __name__ == "__main__":
    sys.exit(main())
