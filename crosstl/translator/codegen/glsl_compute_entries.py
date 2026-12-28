"""Index the shared helper definitions of a batch of independent GLSL compute entries."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

from ..ast import StageMap
from ..explicit_specializations import functions_by_called_name
from ..stage_utils import normalize_stage_name
from .entry_selection import entry_function_names
from .stage_utils import function_stage_name

__all__ = ["compute_entries"]


@dataclass(frozen=True)
class ComputeEntries:
    """Read-only for one lowered program, including when sent to entry workers."""

    stages: dict
    helpers: dict
    positions: dict

    def view(self, program, name, generator):
        # Leave unavailable names to the full selector for its diagnostic.
        if name not in self.stages:
            return program
        kind, stage = self.stages[name]
        selected = copy(program)
        selected.stages = StageMap()
        selected.stages.append(kind, stage)
        reachable = entry_function_names(
            selected,
            [stage.entry_point],
            generator.function_call_name,
            generator.entry_code_nodes,
            functions_by_name=self.helpers,
        )
        # All overloads of a reached name, in module order. The regular
        # selector copies the retained declarations before legalizing them.
        positions = sorted(i for key in reachable for i in self.positions.get(key, ()))
        selected.functions = [program.functions[i] for i in positions]
        return selected


def compute_entries(generator, program):
    """Index only stage-based compute entries sharing exactly one helper scope."""
    from .GLSL_codegen import GLSLCodeGen

    if type(generator) is not GLSLCodeGen or not getattr(program, "functions", None):
        return None
    entries = {}
    for kind, stage in (getattr(program, "stages", None) or {}).items():
        if normalize_stage_name(kind) != "compute" or getattr(
            stage, "local_functions", None
        ):
            return None
        name = getattr(getattr(stage, "entry_point", None), "name", None)
        if not name or name in entries:
            return None
        entries[name] = kind, stage
    if len(entries) < 2:
        return None
    stage_types = generator.combined_stage_entry_types()
    positions = {}
    for i, function in enumerate(program.functions):
        if function_stage_name(function) in stage_types:
            return None
        positions.setdefault(getattr(function, "name", None), []).append(i)
    return ComputeEntries(
        entries, functions_by_called_name(program.functions), positions
    )
