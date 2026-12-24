"""The names of the CrossGL structures that stand for Rust tuples (see :mod:`.tuple_values`)."""

from __future__ import annotations

import re

__all__ = ["tuple_struct_name"]


def tuple_struct_name(element_types):
    """The name of the structure for a tuple of the CrossGL ``element_types``."""
    return "_".join(
        ["Tuple", *(re.sub(r"\W+", "_", name).strip("_") for name in element_types)]
    )
