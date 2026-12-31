"""Check complete native sums with either separate or fused multiply-add rounding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import scalar_operators

if TYPE_CHECKING:
    import numpy as np

MATRIX = "matrix-vector-product"
NESTED = "array-of-arrays"
DYNAMIC = "vector-dynamic-index"
INPUTS = {MATRIX: ("fin",), NESTED: ("fin", "iin"), DYNAMIC: ("fin", "iin")}
CATEGORIES = {MATRIX: "operator", NESTED: "type", DYNAMIC: "type"}


def accepts(feature):
    return (
        feature.name in INPUTS
        and feature.category == CATEGORIES[feature.name]
        and feature.stage == "compute"
        and not feature.signature
        and not feature.counterpart
        and not feature.target
        and not feature.extension
    )


@dataclass(frozen=True)
class Reference:
    name: str
    fused: np.ndarray
    separate: np.ndarray
    rule: str

    def check(self, actual):
        import numpy as np

        if actual.dtype != np.uint32 or actual.shape != self.fused.shape:
            return False, {
                "reason": f"the native {self.name} has an incomplete readback"
            }
        active = len(self.separate)
        wrong = actual != self.fused
        wrong[:active] &= actual[:active] != self.separate
        indices = np.flatnonzero(wrong)
        if not len(indices):
            return True, {}
        i = indices[0]
        expected = f"{self.fused[i]:#010x}"
        if i < active and self.separate[i] != self.fused[i]:
            expected += f" or {self.separate[i]:#010x}"
        rule = self.rule if i < active else "untouched padding"
        return False, {
            "reason": (
                f"the native {self.name} wrote {actual[i]:#010x} at word {i}, "
                f"expected {expected} ({rule})"
            )
        }


def reference(name, data, threads, count, unwritten, *, native=None):
    """Check the native summary without changing the two-program comparison."""
    import numpy as np

    if name not in INPUTS or len(data) != len(INPUTS[name]):
        return None
    values = data[0]
    if (
        values.dtype != np.float32
        or values.ndim != 1
        or len(values) < threads
        or not 0 < threads <= count
    ):
        return None
    f = values[:threads]
    if (
        not np.isfinite(f).all()
        or np.any(np.abs(f) > 4)
        or np.any((f != 0) & (np.abs(f) < np.finfo(np.float32).tiny))
    ):
        return None
    fused = np.full(count, unwritten, np.uint32)
    if name == MATRIX:
        # The first component is exactly 3f. A failed comparison writes 32,
        # outside the second component's range [-11, 13].
        label = "matrix-vector products"
        first = (1 + 3 * f.astype(np.float64)).astype(np.float32)
        second = np.float32(1) + np.float32(3) * f
    else:
        indices = data[1]
        if indices.dtype != np.int32 or indices.shape != values.shape:
            return None
        if name == DYNAMIC:
            label = "dynamically indexed components"
            pair = _dynamic(f, indices[:threads])
        else:
            label = "nested-array elements"
            pair = _nested(f, indices[:threads])
        if pair is None:
            return None
        first, second = pair
    fused[:threads] = first.view(np.uint32)
    separate = second.view(np.uint32)
    rule = scalar_operators.identify(label, native, *data, fused, separate)
    return Reference(name, fused, separate, rule)


def _dynamic(values, indices):
    import numpy as np

    # After the indexed write, the next component is untouched and x
    # equals the input only at index zero. 1024 cannot be a valid sum.
    k = indices & 3
    neighbor = np.array([20, 40, 80, 10], np.float32)[k]
    x = np.where(k == 0, values, np.float32(1))
    product = values.astype(np.float64) * 100
    rounded = product.astype(np.float32)
    fused = (product + neighbor).astype(np.float32) + x
    separate = (rounded + neighbor) + x

    # Mesa can add x to the rounded product first. Only check inputs
    # for which the three evaluation orders give at most two exact words.
    first_x = (rounded + x) + neighbor
    if np.any((fused != separate) & (fused != first_x) & (separate != first_x)):
        return None
    return fused, np.where(fused == separate, first_x, separate)


def _nested(values, indices):
    import numpy as np

    # Row 0 gives (500 + 10f) + 3. Row 1 gives (100f + 20) + 3.
    # Only the product involving the input can lose precision.
    row = (indices & 1) != 0
    scale = np.where(row, 100.0, 10.0)
    base = np.where(row, 20.0, 500.0)
    product = values.astype(np.float64) * scale
    rounded = product.astype(np.float32).astype(np.float64)
    fused = (product + base).astype(np.float32) + np.float32(3)
    separate = (rounded + base).astype(np.float32) + np.float32(3)

    # A different input might admit a third result if 3 were added earlier.
    # This check applies only when the two roundings cover those sums too.
    for term in (product, rounded):
        for result in (
            (term + (base + 3)).astype(np.float32),
            ((term + 3).astype(np.float32).astype(np.float64) + base).astype(
                np.float32
            ),
        ):
            if np.any((result != fused) & (result != separate)):
                return None
    return fused, separate


def unverified(name):
    operation = "matrix-vector product" if name == MATRIX else name
    return f"cannot verify the {operation} input range"


def mismatch(name, data, actual, threads, count, unwritten):
    """Direct ES and OpenCL checks must verify the original before comparison."""
    expected = reference(name, data, threads, count, unwritten)
    if expected is None:
        return unverified(name)
    ok, detail = expected.check(actual)
    if not ok:
        return "its native probe diverged from the expected output\n" + detail["reason"]
    return ""
