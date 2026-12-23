"""Atomic-add, atomic-exchange, atomic-compare-exchange and atomic-min-max probes: atomic operations on a word of
workgroup memory whose returned value the probe uses, in every language that has them.

The probe of an atomic function (:mod:`..probes`) works on the output element and drops what the call returns, so it
does not notice a translation that returns the new value instead of the one before. Each probe here stores a value in
the word, applies the operation, and writes both the returned value and the value the word holds afterwards. A quarter
of the compare-exchanges succeed, so swapped arguments also change the result, and the minimum and maximum take
negative operands, so an unsigned operation does.

Metal, WGSL and Rust load and store the word atomically. HLSL and Slang return the value through an argument, Metal and
Mojo's compare-exchange through the expected value. Mojo's ``Atomic`` has no exchange, and WebGL 2 no compute stage.
"""

from __future__ import annotations

from .base import ABSENT, Template

NAMES = (
    "atomic-add",
    "atomic-exchange",
    "atomic-compare-exchange",
    "atomic-min-max",
)

# Each probe's steps: ``{set:n}`` stores ``n`` in the word, ``{get}`` loads it, and ``{int:a:add:5}`` declares ``a`` as
# what the addition of 5 returns.
_START = {
    "atomic-add": "iin[i]",
    "atomic-exchange": "iin[i]",
    "atomic-compare-exchange": "iin[i] & 3",
    "atomic-min-max": "iin[i] - 8",
}
_CALLS = {
    "atomic-add": (("a", "add", "5"),),
    "atomic-exchange": (("a", "exchange", "20"),),
    "atomic-compare-exchange": (("a", "compare", "3, 20"),),
    "atomic-min-max": (("a", "max", "-3"), ("b", "min", "2")),
}
_RESULT = {
    "atomic-add": "a * 100 + {get}",
    "atomic-exchange": "a * 100 + {get}",
    "atomic-compare-exchange": "a * 100 + {get}",
    "atomic-min-max": "a * 100 + b * 10 + {get}",
}


def _body(name: str, store: str, call, load: str, convert: str = "float({})") -> str:
    """The probe's statements; ``store`` and ``convert`` format the value they take, and ``call`` writes the
    declaration of the value an operation returns."""
    lines = [store.format(_START[name])]
    lines += [call(*step) for step in _CALLS[name]]
    value = convert.format(_RESULT[name].replace("{get}", load))
    return "\n".join((*lines, f"outp[i] = {value};"))


def _returning(functions: dict[str, str], word: str, declare: str = "int"):
    """The calls of a language whose operations return the value before."""
    return lambda name, operation, operands: (
        f"{declare} {name} = {functions[operation]}({word}, {operands});"
    )


_GLSL = {
    "add": "atomicAdd",
    "exchange": "atomicExchange",
    "compare": "atomicCompSwap",
    "min": "atomicMin",
    "max": "atomicMax",
}
_HLSL = {
    "add": "InterlockedAdd",
    "exchange": "InterlockedExchange",
    "compare": "InterlockedCompareExchange",
    "min": "InterlockedMin",
    "max": "InterlockedMax",
}
_CUDA = {
    "add": "atomicAdd",
    "exchange": "atomicExch",
    "compare": "atomicCAS",
    "min": "atomicMin",
    "max": "atomicMax",
}
_OPENCL = {
    "add": "atomic_add",
    "exchange": "atomic_xchg",
    "compare": "atomic_cmpxchg",
    "min": "atomic_min",
    "max": "atomic_max",
}
_METAL = {
    "add": "atomic_fetch_add_explicit",
    "exchange": "atomic_exchange_explicit",
    "min": "atomic_fetch_min_explicit",
    "max": "atomic_fetch_max_explicit",
}


def _interlocked(name: str, operation: str, operands: str) -> str:
    return f"int {name};\n{_HLSL[operation]}(cell, {operands}, {name});"


def _metal(name: str, operation: str, operands: str) -> str:
    order = "memory_order_relaxed"
    if operation == "compare":
        expected, desired = operands.split(", ")
        return (
            f"int {name} = {expected};\n"
            f"atomic_compare_exchange_weak_explicit(&cell, &{name}, {desired}, {order}, {order});"
        )
    return f"int {name} = {_METAL[operation]}(&cell, {operands}, {order});"


def _wgsl(name: str, operation: str, operands: str) -> str:
    if operation == "compare":
        call = f"atomicCompareExchangeWeak(&cell, {operands}).old_value"
    else:
        call = f"{_GLSL[operation]}(&cell, {operands})"
    return f"let {name} = {call};"


def _program(declaration: str, functions: dict[str, str]) -> dict[str, Template]:
    call = _returning(functions, "cell")
    return {
        name: Template(_body(name, "cell = {};", call, "cell"), declaration)
        for name in NAMES
    }


def _kernel(
    declaration: str, functions: dict[str, str], convert: str
) -> dict[str, Template]:
    call = _returning(functions, "&cell")
    return {
        name: Template(
            f"{declaration}\n{_body(name, 'cell = {};', call, 'cell', convert)}"
        )
        for name in NAMES
    }


GLSL = _program("shared int cell;", _GLSL)
CROSSGL = _program("shared int cell;", {**_GLSL, "compare": "atomicCompareExchange"})
FAMILY = {
    name: Template(
        _body(name, "cell = {};", _interlocked, "cell"), "groupshared int cell;"
    )
    for name in NAMES
}
CUDA = _kernel("__shared__ int cell;", _CUDA, "float({})")
OPENCL = _kernel("__local int cell;", _OPENCL, "(float)({})")
METAL = {
    name: Template(
        "threadgroup atomic_int cell;\n"
        + _body(
            name,
            "atomic_store_explicit(&cell, {}, memory_order_relaxed);",
            _metal,
            "atomic_load_explicit(&cell, memory_order_relaxed)",
        )
    )
    for name in NAMES
}
WGSL = {
    name: Template(
        _body(name, "atomicStore(&cell, {});", _wgsl, "atomicLoad(&cell)", "f32({})"),
        "var<workgroup> cell: atomic<i32>;",
    )
    for name in NAMES
}
WEBGL = dict.fromkeys(NAMES, ABSENT)

_RUST = {
    "add": "atomic_i_add",
    "exchange": "atomic_exchange",
    "compare": "atomic_compare_exchange",
    "min": "atomic_s_min",
    "max": "atomic_s_max",
}
_RUST_SCOPE = "{ Scope::Workgroup as u32 }"
_RUST_ORDER = "{ Semantics::NONE.bits() }"


def _rust(name: str, operation: str, operands: str) -> str:
    orders = _RUST_ORDER
    if operation == "compare":
        # spirv-std takes the new value before the one it compares with.
        expected, desired = operands.split(", ")
        operands, orders = f"{desired}, {expected}", f"{_RUST_ORDER}, {_RUST_ORDER}"
    call = f"{_RUST[operation]}::<_, {_RUST_SCOPE}, {orders}>(cell, {operands})"
    return f"let {name} = unsafe {{ {call} }};"


RUST = {
    name: Template(
        _body(name, "*cell = {};", _rust, "*cell", "({}) as f32"),
        params="#[spirv(workgroup)] cell: &mut i32",
    )
    for name in NAMES
}

_MOJO_LOAD = "Atomic.load[ordering=Ordering.RELAXED](cell)"
# The minimum and the maximum return nothing, so the probe loads the value before each.
_MOJO_CALLS = {
    "atomic-add": "var a = Atomic.fetch_add[ordering=Ordering.RELAXED](cell, 5)\n",
    "atomic-compare-exchange": (
        "var a: Int32 = 3\n"
        "_ = Atomic.compare_exchange[success_ordering=Ordering.RELAXED, failure_ordering=Ordering.RELAXED]"
        "(cell, a, 20)\n"
    ),
    "atomic-min-max": (
        f"var a = {_MOJO_LOAD}\nAtomic.max[ordering=Ordering.RELAXED](cell, -3)\n"
        f"var b = {_MOJO_LOAD}\nAtomic.min[ordering=Ordering.RELAXED](cell, 2)\n"
    ),
}
MOJO = {
    "atomic-exchange": ABSENT,
    **{
        name: Template(
            "var cell = stack_allocation[1, Int32, address_space=AddressSpace.SHARED]()\n"
            f"cell[0] = {_START[name]}\n{calls}"
            f"outp[i] = Float32({_RESULT[name].replace('{get}', _MOJO_LOAD)})",
            prelude="from std.atomic import Atomic, Ordering\nfrom std.memory import stack_allocation\n"
            "from max.gpu.memory import AddressSpace",
        )
        for name, calls in _MOJO_CALLS.items()
    },
}
