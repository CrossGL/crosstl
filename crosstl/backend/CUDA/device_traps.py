"""Check CUDA and HIP kernel bodies once template arguments have selected their branches."""

from ...translator.semantics.device_traps import refuse_trapping_kernels
from ..common_ast import FunctionCallNode, FunctionNode
from .record_types import parameter_name


def _calls(function):
    if not isinstance(function.body, (list, tuple)):
        return
    for call in function.body:
        if not isinstance(call, FunctionCallNode) or not isinstance(call.name, str):
            return
        yield call.name, call.args, call


def _parameter_names(function):
    return tuple(parameter_name(p) for p in function.params or ())


def check_kernel_traps(program, target):
    """A selected entry or a file to be linked needs normal name resolution first."""
    if target is None:
        return
    if hasattr(program, "kernels"):
        entries = program.kernels
        functions = [*program.functions, *entries]
    else:
        functions = [f for f in program.statements if isinstance(f, FunctionNode)]
        entries = (f for f in functions if "__global__" in f.qualifiers)
    refuse_trapping_kernels(target, functions, entries, _calls, _parameter_names)
