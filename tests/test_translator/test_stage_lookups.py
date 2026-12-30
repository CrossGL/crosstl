"""Entry identity, mutation and work per entry in multi-stage libraries."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.codegen.generic_pointer_spaces import program_function_nodes
from crosstl.translator.semantics import memory_pointers
from crosstl.translator.semantics.fragment_positions import widen_fragment_positions
from crosstl.translator.semantics.nested_stage_interfaces import (
    flatten_nested_stage_interfaces,
)
from crosstl.translator.semantics.rewrite import child_slots, get_child, set_child


class CountedStages(A.StageMap):
    scans = 0
    copies = 0

    def values(self):
        self.scans += 1
        yield from super().values()

    def all_for_stage(self, key):
        self.copies += 1
        return super().all_for_stage(key)


def _library(count):
    program = A.ShaderNode("Library", A.ExecutionModel.COMPUTE_KERNEL)
    program.stages = CountedStages()
    for i in range(count):
        entry = A.FunctionNode(f"kernel_{i}", "void", [], A.BlockNode([]))
        program.stages.append("compute", A.StageNode(A.ShaderStage.COMPUTE, entry))
    return program


@pytest.mark.parametrize(
    "transform", [flatten_nested_stage_interfaces, widen_fragment_positions]
)
def test_interface_scans_do_not_grow_with_the_number_of_entries(transform):
    small, large = _library(2), _library(64)
    for program in (small, large):
        transform(program, "metal")
    assert large.stages.scans == small.stages.scans


def test_saved_slots_observe_replacements_without_recopied_siblings():
    program = _library(8)
    entries = program.stages.all_for_stage("compute")
    slots = [(f, k) for f, k in child_slots(program) if f == "stages"]
    copies = program.stages.copies
    set_child(program, *slots[0], entries[3])
    set_child(program, *slots[5], entries[3])
    assert [get_child(program, *s) for s in slots] == [
        entries[3],
        *entries[1:5],
        entries[3],
        *entries[6:],
    ]
    assert program.stages.copies == copies
    entries.clear()
    assert get_child(program, *slots[5]) is program.stages["compute"]


def _entry():
    pos = A.ParameterNode(
        "pos",
        A.VectorType(A.PrimitiveType("float"), 2),
        attributes=[A.AttributeNode("gl_FragCoord")],
    )
    return A.FunctionNode("same", "void", [pos], A.BlockNode([]), qualifiers=["frag"])


def test_first_explicit_stage_wins_by_identity_and_is_rechecked_on_the_next_pass():
    shared, other, standalone = _entry(), _entry(), _entry()
    program = A.ShaderNode(
        "Mixed",
        A.ExecutionModel.GRAPHICS_PIPELINE,
        functions=[shared, standalone],
    )
    program.stages.append("vertex", A.StageNode(A.ShaderStage.VERTEX, shared))
    program.stages.append("fragment", A.StageNode("frag", shared))
    program.stages.append("fragment", A.StageNode("frag", other))
    widen_fragment_positions(program, "metal")
    assert shared.parameters[0].param_type.size == 2
    assert other.parameters[0].param_type.size == 4
    assert standalone.parameters[0].param_type.size == 4

    program.stages.replace_stage(
        "vertex", 0, A.StageNode(A.ShaderStage.VERTEX, _entry())
    )
    widen_fragment_positions(program, "metal")
    assert shared.parameters[0].param_type.size == 4


def test_pointer_passes_scan_stages_once_per_pass_instead_of_per_function():
    counts = []
    for count in (2, 64):
        program = _library(count)
        for stage in program.stages.all_for_stage("compute"):
            stage.local_functions = [
                A.FunctionNode("helper", "void", [], A.BlockNode([]))
            ]
        assert not memory_pointers._mentions_pointers(program, False)
        memory_pointers._point_moved_buffers(program)
        assert not memory_pointers._walks_padded_vectors(program, "metal")
        memory_pointers.PointerLowering(program, "wgsl", False)
        counts.append((program.stages.scans, program.stages.copies))
    assert counts[0] == counts[1]


def test_only_entry_repeats_are_skipped_when_enumerating_functions():
    program = _library(3)
    first, second, last = program.stages.all_for_stage("compute")
    shared, other = first.entry_point, second.entry_point
    other.name = shared.name
    program.functions.append(shared)
    first.local_functions = [shared]
    second.local_functions = [other]
    last.entry_point = shared
    assert program_function_nodes(program) == [shared, shared, other]


def test_pointer_entry_status_follows_identity_and_stage_replacement():
    program = _library(2)
    stage = program.stages.stage_at("compute", 1)
    entry = stage.entry_point
    entry.parameters = [A.ParameterNode("p", A.PointerType(A.PrimitiveType("float")))]
    program.functions.append(entry)
    assert not memory_pointers._mentions_pointers(program, False)
    stage.entry_point = A.FunctionNode(entry.name, "void", [], A.BlockNode([]))
    assert memory_pointers._mentions_pointers(program, False)
    entry.qualifiers = ["compute"]
    assert not memory_pointers._mentions_pointers(program, False)
