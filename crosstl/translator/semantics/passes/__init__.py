"""The passes of :func:`~crosstl.translator.semantics.apply_rule_carrying`, in the order they run.

Each module holds one group: its ``run`` calls the group's passes in order, and :data:`GROUPS` lists the groups in
order. A pass describes itself in the docstring of its own module, so adding one takes its import and its call in the
group it belongs to. A group whose passes depend on an earlier group says so in its docstring.
"""

from __future__ import annotations

from . import (
    arithmetic,
    constants,
    expressions,
    inputs,
    names,
    resources,
    stages,
    storage,
    types,
)

__all__ = ["GROUPS"]

GROUPS = (
    names,
    inputs,
    constants,
    types,
    expressions,
    stages,
    storage,
    resources,
    arithmetic,
)
