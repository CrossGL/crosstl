"""OpenCL C rounds ties away from zero for round and to the even integer for rint."""

from .model import Param, Signature, Type

MISMATCH = "native rounded value differs from the expected binary32 word"
_SIGNATURE = Signature(Type("float"), (Param(Type("float")),))
_SPELLINGS = {"rint": "roundEven", "round": "round"}


def entry(source):
    """These scalar probes have no helpers before the kernel."""
    return source


def checked(name, group):
    return group == "math" and name in ("round", "rint")


def accepts(feature, layout):
    return (
        feature.language == "opencl"
        and feature.category == "function"
        and feature.stage == "compute"
        and feature.signature == _SIGNATURE
        and feature.crossgl == _SPELLINGS[feature.name]
        and not (
            feature.counterpart
            or feature.spelling
            or feature.extension
            or feature.target
        )
        and layout == (("fin",), "float")
    )


def prepare(name, original, threads):
    """Keep the first upload and check both sides of the 0.5 and 2.5 boundaries."""
    import numpy as np

    if original.dtype != np.float32 or original.ndim != 1 or original.size < threads:
        return None
    # At 0.5 the next binary32 is twice as far away as the previous one.
    values = (
        0.0,
        0.5,
        1.5,
        2.5,
        3.5,
        0.5 - 2**-25,
        0.5 + 2**-24,
        2.5 - 2**-22,
        2.5 + 2**-22,
    )
    samples = np.array([v * sign for v in values for sign in (1, -1)], dtype=np.float32)
    second = np.resize(samples, original.shape)
    both = np.concatenate((original[:threads], second[:threads])).astype(np.float64)
    if name == "round":
        # Add in binary64. Rounding the intermediate to binary32 would
        # turn the predecessor of 0.5 into an apparent tie.
        rounded = np.copysign(np.floor(np.abs(both) + 0.5), both)
    else:
        rounded = np.rint(both)
    return second, rounded.astype(np.float32).view(np.uint32)
