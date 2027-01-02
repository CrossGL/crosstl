"""Index the shared helper definitions of independent GLSL and HLSL compute entries."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

from ..ast import StageMap
from ..entry_names import has_source_entry_names
from ..explicit_specializations import (
    explicit_specializations,
    functions_by_called_name,
)
from ..stage_utils import normalize_stage_name
from .entry_selection import entry_function_names
from .stage_utils import function_stage_name

__all__ = ["compute_entries"]


@dataclass(frozen=True)
class ComputeEntries:
    """Read-only for one lowered program, including when sent to entry workers."""

    stages: dict
    qualified: dict
    helpers: dict
    positions: dict
    has_source_names: bool = True

    def view(self, program, name, generator):
        # Leave unavailable names to the full selector for its diagnostic.
        if name not in self.stages and name not in self.qualified:
            return program
        selected = copy(program)
        positions = []
        if name in self.stages:
            kind, stage = self.stages[name]
            selected.stages = StageMap()
            selected.stages.append(kind, stage)
            entry = stage.entry_point
        else:
            position = self.qualified[name]
            positions.append(position)
            entry = program.functions[position]
            if not self.helpers:
                selected.functions = [entry]
                return selected
        reachable = entry_function_names(
            selected,
            [entry],
            generator.function_call_name,
            generator.entry_code_nodes,
            functions_by_name=self.helpers,
        )
        # All overloads of a reached name, in module order. The regular
        # selector copies the retained declarations before legalizing them.
        positions.extend(i for key in reachable for i in self.positions.get(key, ()))
        selected.functions = [program.functions[i] for i in sorted(positions)]
        return selected


def compute_entries(generator, program):
    """Index only compute entries sharing exactly one helper scope."""
    from .GLSL_codegen import GLSLCodeGen

    if not getattr(program, "functions", None):
        return None
    if type(generator) is GLSLCodeGen:
        stage_types = generator.combined_stage_entry_types()
    else:
        from .directx_codegen import HLSLCodeGen

        if type(generator) is not HLSLCodeGen:
            return None
        stage_types = generator.stage_entry_types()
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
    qualified = {}
    helpers = []
    positions = {}
    for i, function in enumerate(program.functions):
        name = getattr(function, "name", None)
        kind = function_stage_name(function)
        if kind in stage_types:
            # The selector removes the other entry functions before resolving calls.
            if entries or kind != "compute" or not name or name in qualified:
                return None
            qualified[name] = i
        else:
            helpers.append(function)
            positions.setdefault(name, []).append(i)
    if len(entries) + len(qualified) < 2:
        return None
    by_name = functions_by_called_name(helpers)
    # A stage-qualified specialization or a same-name helper can alter
    # overload resolution when the entry itself is removed from the index.
    if qualified and (
        not qualified.keys().isdisjoint(by_name)
        or explicit_specializations(program.functions[i] for i in qualified.values())
    ):
        return None
    return ComputeEntries(
        entries, qualified, by_name, positions, has_source_entry_names(program)
    )
