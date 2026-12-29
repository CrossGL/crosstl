"""Tie compiled-kernel dispatches to the packages their traced sources name.

A compiled dispatch records the SHA-256 of its generated source. The audit
finds the cached package of that source, checks that the cached source, its
translated artifact and the retained native modules are unchanged, and that
the launch named the package's entry point and geometry. The upstream tests
compare the values with MLX's own composed operations.
"""

import hashlib
from pathlib import Path

from crosstl.project.runtime_values import pack_scalars
from demos.integrations.mlx.portable_host import compiled_inputs, compiled_layout
from demos.integrations.mlx.portable_host.compiled_packages import (
    CACHE_DIRECTORY,
    CompiledPackageCache,
)
from demos.integrations.mlx.portable_host.element_storage import packet
from demos.integrations.mlx.portable_host.gather_evidence import (
    audit_native_execution,
    require,
)
from demos.integrations.mlx.portable_host.lazy_package_evidence import (
    GEOMETRY,
    require_unchanged,
)


def is_compiled(event):
    return isinstance(event.get("entry"), str) and event["entry"].startswith(
        compiled_layout.ENTRY_PREFIX
    )


def cache(mlx_root, packages, target):
    return CompiledPackageCache(mlx_root, Path(packages) / CACHE_DIRECTORY, target)


def audit_event(event, compiled):
    """Check one compiled dispatch against the package of its traced source."""
    entry = event["entry"]
    compiled_layout.variant(entry)
    require(
        event["target"] == compiled.target, "Compiled dispatch targets another backend"
    )
    (descriptor, directory), source = compiled.find(entry, event["sourceHash"])
    require_unchanged(descriptor, directory)
    parameters = [list(item) for item in compiled_layout.parse(entry, source)]
    require(
        event["artifact"] == descriptor["artifact"]
        and event["dispatchVersion"] == 3
        and Path(event["packageRoot"]).resolve() == Path(directory).resolve()
        and event["parameters"] == parameters
        and event["compiledMetadata"]["variant"] == compiled_layout.variant(entry)
        and event["compiledMetadata"]["workPerThread"]
        == compiled_layout.work_per_thread(source),
        "Compiled dispatch does not name its cached artifact",
    )
    request = event["details"]["request"]
    require(
        request["target"] == compiled.target
        and request["entryPoint"] == descriptor["entryPoint"]["name"]
        and all(request["dispatch"][key] == event[key] for key in GEOMETRY),
        "Compiled native launch differs",
    )
    if compiled_inputs.groups(compiled.target, parameters):
        audit_packed_inputs(event, descriptor, parameters)
    audit_native_execution(event)


def audit_packed_inputs(event, descriptor, parameters):
    """Reconstruct the physical buffers from the original tape operands."""
    target = event["target"]
    dtypes = {name: dtype for name, dtype, output in parameters if not output}
    operands = event["operandValues"]
    require(set(operands) == set(dtypes), "Compiled tape operands differ")
    uploads = compiled_inputs.uploads(target, parameters, operands)
    dtypes[compiled_inputs.OFFSETS] = "uint32"
    names = {
        binding["provenance"]["sourceResource"]["parameter"]: binding["name"]
        for binding in descriptor["bindings"]
        if "sourceResource" in binding.get("provenance", {})
    }
    details = event["details"]
    observations = details["inputObservations"]
    require(
        set(observations) == {names[name] for name in uploads},
        "Compiled input observations differ",
    )
    for name, words in uploads.items():
        value = packet(dtypes[name], target, words)
        payload = pack_scalars(
            value["values"], "uint32" if value.get("encoding") else value["dtype"]
        )
        require(payload is not None, "Compiled input words do not fit")
        binding = names[name]
        receipt = observations[binding]
        snapshot = receipt["uploadSnapshot"]
        require(
            receipt["unchanged"] is True
            and snapshot == details["request"]["buffers"][binding]["uploadSnapshot"]
            and snapshot["shape"] == value["shape"]
            and snapshot["dtype"] == value["dtype"]
            and snapshot.get("encoding") == value.get("encoding")
            and snapshot["elementCount"] == len(value["values"])
            and snapshot["sizeBytes"] == len(payload)
            and snapshot["sha256"]
            == receipt["observedSHA256"]
            == hashlib.sha256(payload).hexdigest()
            and bytes.fromhex(receipt["observedBytes"]) == payload,
            "Compiled input observation differs from the packed tape",
        )
