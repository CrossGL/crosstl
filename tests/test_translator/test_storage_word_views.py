"""Writes and atomics through same-width 32-bit views of storage words.

A storage view whose element is one 32-bit scalar addresses whole backing
words, so stores are bit casts and atomics operate on the backing word. A
record whose only member is one 32-bit scalar has that scalar's layout, so it
may be the backing element or the view.
"""

import os
import shutil
import struct
import sys

import pytest

import crosstl
from crosstl.project import build_native_loader_dispatch_request
from crosstl.translator import parse
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.codegen.scalar_wrapper_views import (
    normalize_scalar_wrapper_views,
)
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_boolean_buffer_runtime import _bound_values
from tests.test_translator.test_loop_updates import _execute
from tests.test_translator.test_memory_views import _results
from tests.test_translator.test_metal_builtin_ownership import _compile
from tests.test_translator.test_software_subgroup_product import _package

REQUIRE_ENV = "CROSTL_REQUIRE_STORAGE_WORD_VIEW_RUNTIME"
TARGETS = ("metal", "directx", "opengl")
TOOLS = {"metal": "xcrun", "directx": "dxc", "opengl": "glslangValidator"}

_PRELUDE = """#include <metal_stdlib>
using namespace metal;

struct Words {
  atomic<uint> val;
};

struct Lanes {
  atomic<float> val;
};

struct Pair {
  float real;
  float imag;
};
"""

_BODIES = {
    # Two float halves added into uint words through wrapper records.
    "wrapper_add": (
        "device Words* words",
        """device Lanes* lanes = reinterpret_cast<device Lanes*>(words);
  observed[2 * i] = atomic_fetch_add_explicit(
      &(lanes[2 * i].val), updates[i].real, memory_order_relaxed);
  observed[2 * i + 1] = atomic_fetch_add_explicit(
      &(lanes[2 * i + 1].val), updates[i].imag, memory_order_relaxed);""",
    ),
    "wrapper_exchange": (
        "device Words* words",
        """device Lanes* lanes = reinterpret_cast<device Lanes*>(words);
  observed[2 * i] = atomic_exchange_explicit(
      &(lanes[2 * i].val), updates[i].real, memory_order_relaxed);
  observed[2 * i + 1] = atomic_load_explicit(
      &(lanes[2 * i + 1].val), memory_order_relaxed);""",
    ),
    "scalar_add": (
        "device atomic<uint>* words",
        """device atomic<float>* lanes = reinterpret_cast<device atomic<float>*>(words);
  observed[2 * i] = atomic_fetch_add_explicit(
      &lanes[2 * i], updates[i].real, memory_order_relaxed);
  observed[2 * i + 1] = atomic_fetch_add_explicit(
      &lanes[2 * i + 1], updates[i].imag, memory_order_relaxed);""",
    ),
    "scalar_store": (
        "device uint* words",
        """device float* lanes = reinterpret_cast<device float*>(words);
  lanes[2 * i] += updates[i].real;
  lanes[2 * i + 1] = updates[i].imag;
  observed[2 * i] = lanes[2 * i];
  observed[2 * i + 1] = lanes[2 * i + 1];""",
    ),
}

_INITIAL = (1.5, -2.25, 3.0, 0.125, 10.0, -0.5)
_UPDATES = ((0.25, 4.0), (-1.0, 0.5), (2.5, -3.75))


def _source(case):
    words, body = _BODIES[case]
    return f"""{_PRELUDE}
kernel void word_views({words} [[buffer(0)]],
                       const device Pair* updates [[buffer(1)]],
                       device float* observed [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {{
  {body}
}}
"""


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _expected(case):
    words, observed = [], []
    for thread, update in enumerate(_UPDATES):
        for lane in range(2):
            initial = _INITIAL[2 * thread + lane]
            value = update[lane]
            if case in {"wrapper_add", "scalar_add"}:
                words.append(_bits(_f32(initial + value)))
                observed.append(initial)
            elif case == "wrapper_exchange":
                words.append(_bits(value if lane == 0 else initial))
                observed.append(initial)
            else:
                stored = _f32(initial + value) if lane == 0 else value
                words.append(_bits(stored))
                observed.append(stored)
    return words, observed


def _translate(tmp_path, source, target):
    path = tmp_path / "views.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(_BODIES))
def test_word_view_translates_and_compiles(tmp_path, target, case):
    generated = _translate(tmp_path, _source(case), target)
    if target == "metal":
        # The round trip keeps the view, including a wrapper record view.
        view = "Lanes" if case.startswith("wrapper") else "float"
        assert f"reinterpret_cast<device {view}*>(words)" in generated
    else:
        assert "asfloat(" in generated or "uintBitsToFloat(" in generated
        assert "Lanes" not in generated.split("void", 1)[-1]
    if shutil.which(TOOLS[target]):
        _, module = _compile(generated, target, tmp_path)
        assert module.is_file() and module.stat().st_size


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_word_view_float_atomic_updates_backing_words(tmp_path, target):
    generated = _translate(tmp_path, _source("wrapper_add"), target)
    if target == "directx":
        assert "InterlockedCompareExchange(storage[index0].val" in generated
        assert "InterlockedCompareExchangeFloatBitwise" not in generated
    else:
        assert "atomicCompSwap(words[crossgl_float_index0].val" in generated
        # The uint backing words are not rewritten as float storage.
        assert "Words words[]" in generated


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_word_view_integer_atomic_uses_backing_word(tmp_path, target):
    source = _PRELUDE + """
struct Counts {
  atomic<uint> val;
};

kernel void maxima(device Words* words [[buffer(0)]],
                   const device uint* updates [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  device Counts* counts = reinterpret_cast<device Counts*>(words);
  atomic_fetch_max_explicit(&(counts[i].val), updates[i], memory_order_relaxed);
}
"""
    generated = _translate(tmp_path, source, target)
    intrinsic = "InterlockedMax(words[" if target == "directx" else "atomicMax(words["
    assert intrinsic in generated
    assert "].val, " in generated.split(intrinsic, 1)[1]
    if shutil.which(TOOLS[target]):
        _compile(generated, target, tmp_path)


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_word_view_signed_atomic_compares_unsigned_words_as_signed(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void maxima(device atomic<uint>* out [[buffer(0)]],
                   const device int* updates [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  device atomic<int>* signed_view = reinterpret_cast<device atomic<int>*>(out);
  atomic_fetch_max_explicit(&signed_view[i], updates[i], memory_order_relaxed);
}
"""
    buffers = [("i", (-5, 7, -9)), ("i", (-2, -3, 4))]
    values = kernel_values(tmp_path, source, target, buffers, 3)
    assert values[0] == [-2, 7, 4]


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_narrow_view_atomics_stay_refused(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void bytes(device atomic<uint>* out [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {
  device atomic<ushort>* halves = reinterpret_cast<device atomic<ushort>*>(out);
  atomic_fetch_add_explicit(&halves[i], ushort(1), memory_order_relaxed);
}
"""
    with pytest.raises(ValueError) as error:
        _translate(tmp_path, source, target)
    if target == "directx":
        assert "requires a scalar int or uint target, got uint16" in str(error.value)
    else:
        assert isinstance(error.value, PointerReinterpretationError)
        assert error.value.reason == "atomic-requires-word-view"


_RECORD_VIEWS = {
    # Two members: the view element is not one word.
    "two_members": (
        "struct Lanes2 { atomic<float> val; atomic<float> other; };",
        "device Lanes2* lanes = reinterpret_cast<device Lanes2*>(out);\n"
        "  atomic_fetch_add_explicit(&(lanes[i].val), 1.0f, memory_order_relaxed);",
    ),
    # A 16-bit member: the record is not a 32-bit word.
    "narrow_member": (
        "struct Halves { half val; };",
        "device Halves* lanes = reinterpret_cast<device Halves*>(out);\n"
        "  lanes[i].val = half(1.0h);",
    ),
    # The record escapes as a whole value, which Metal can still express.
    "whole_record": (
        "struct Plain { float val; };",
        "device Plain* lanes = reinterpret_cast<device Plain*>(out);\n"
        "  Plain copy = lanes[i];\n"
        "  lanes[i + 1].val = copy.val;",
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(_RECORD_VIEWS))
def test_record_views_are_native_metal_and_word_exchanges_elsewhere(
    tmp_path, target, case
):
    declaration, body = _RECORD_VIEWS[case]
    source = f"""#include <metal_stdlib>
using namespace metal;
{declaration}
kernel void views(device uint* out [[buffer(0)]],
                  uint i [[thread_position_in_grid]]) {{
  {body}
}}
"""
    if target == "metal":
        # Metal casts a pointer to any record it declares with the source's layout.
        generated = _translate(tmp_path, source, target)
        record = declaration.split()[1]
        assert f"reinterpret_cast<device {record}*>(out_)" in generated
        if shutil.which(TOOLS[target]):
            _compile(generated, target, tmp_path)
        return
    words = [0x3F800000, 0x40000000, 0x40400000]
    (after,) = _results(tmp_path, target, source, ".metal", [words])
    expected = {
        "two_members": [0x40000000, 0x40000000, 0x40400000],
        "narrow_member": [0x3F803C00, 0x40000000, 0x40400000],
        "whole_record": [0x3F800000, 0x3F800000, 0x40400000],
    }
    assert after == expected[case]


def test_wrapper_view_used_as_whole_record_is_not_rewritten():
    source = """shader main {
    struct Plain { float val; }
    compute {
        void main(RWStructuredBuffer<uint> words @buffer(0)) {
            device Plain* view = (device Plain*)words;
            Plain copy = view[0];
            view[1].val = copy.val;
        }
    }
}
"""
    assert normalize_scalar_wrapper_views(parse(source)) is False


def _request(root, target, case):
    source, descriptor, package = _package(
        root,
        target,
        "float",
        (1, 1, 1),
        source=_source(case),
        software_subgroups=False,
    )
    words, observed = _expected(case)
    inputs = {
        "words": {
            "dtype": "uint32",
            "shape": [6],
            "values": [_bits(value) for value in _INITIAL],
        },
        "updates": {
            "dtype": "float32",
            "shape": [3, 2],
            "values": [lane for pair in _UPDATES for lane in pair],
        },
        "observed": {"dtype": "float32", "shape": [6], "values": [-99.0] * 6},
    }
    outputs = _bound_values(
        descriptor,
        {
            "words": {"dtype": "uint32", "shape": [6], "values": words},
            "observed": {"dtype": "float32", "shape": [6], "values": observed},
        },
    )
    request = build_native_loader_dispatch_request(
        descriptor,
        package,
        _bound_values(descriptor, inputs),
        outputs,
        {"workgroupCount": [3, 1, 1], "workgroupSize": [1, 1, 1]},
        expected_target=target,
    )
    assert not request.execution_plan.diagnostics
    return source, request, outputs


@pytest.mark.parametrize("case", sorted(_BODIES))
def test_word_view_executes_natively(tmp_path, case):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required word-view execution")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    original, request, expected = _request(tmp_path, target, case)
    _execute(
        request,
        expected,
        tmp_path,
        original_source=original,
        original_entry="word_views",
    )


_HELPER_SOURCE = _PRELUDE + """
void add_lane(device Lanes* object, float value, uint offset) {
  atomic_fetch_add_explicit(&(object[offset].val), value, memory_order_relaxed);
}

void add_word(device Words* object, uint value, uint offset) {
  atomic_fetch_add_explicit(&(object[offset].val), value, memory_order_relaxed);
}

void add_direct(device Words* object, uint value, uint offset) {
  atomic_fetch_add_explicit(&(object[offset].val), value, memory_order_relaxed);
}

void add_both(device Words* object, device Words* bits, uint offset) {
  add_word(object, 1u, offset);
  add_word(bits, 2u, offset);
}

kernel void helpers(device Words* words [[buffer(0)]],
                    const device Pair* updates [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  device Lanes* lanes = reinterpret_cast<device Lanes*>(words);
  add_lane(lanes, updates[i].real, 2 * i);
  add_lane(lanes, updates[i].imag, 2 * i + 1);
  add_direct(words, 1u, 2 * i + 6);
  device Words* bits = reinterpret_cast<device Words*>(words);
  add_both(words, bits, 2 * i + 7);
}
"""


def test_wrapper_views_forwarded_to_helpers_normalize_as_scalar_views():
    ast = parse(crosstl.translate(_source_file(_HELPER_SOURCE), backend="cgl"))
    assert normalize_scalar_wrapper_views(ast) is True
    from crosstl.translator.ast import PointerReinterpretNode

    functions = {function.name: function for function in _functions(ast)}

    def pointee(name, index=0):
        return functions[name].parameters[index].param_type.pointee_type.name

    # A helper that receives a view reaches its records only through the member.
    assert pointee("add_lane") == "float"
    assert pointee("add_word") == "uint"
    # A helper whose callers pass only records keeps its declared type.
    assert pointee("add_direct") == "Words"
    assert (pointee("add_both", 0), pointee("add_both", 1)) == ("Words", "uint")
    calls = [
        node
        for node in _nodes(functions["add_both"])
        if getattr(getattr(node, "function", None), "name", None) == "add_word"
    ]
    # The record pointer reaches the rewritten helper through a scalar view.
    assert isinstance(calls[0].arguments[0], PointerReinterpretNode)
    assert not isinstance(calls[1].arguments[0], PointerReinterpretNode)


@pytest.mark.parametrize("target", ("metal", "opengl"))
def test_wrapper_views_forwarded_to_helpers_translate(tmp_path, target):
    generated = _translate(tmp_path, _HELPER_SOURCE, target)
    if target == "metal":
        assert "reinterpret_cast<device Lanes*>(words)" in generated
    else:
        assert "atomicCompSwap(words[" in generated
        assert "atomicAdd(words[" in generated
    if shutil.which(TOOLS[target]):
        _compile(generated, target, tmp_path)


@pytest.mark.parametrize("target", ("directx", "opengl"))
def test_helpers_add_floats_and_words_to_one_buffer(tmp_path, target):
    words = [0] * 8
    updates = struct.unpack("<2I", struct.pack("<2f", 1.5, -2.0))
    after = _results(tmp_path, target, _HELPER_SOURCE, ".metal", [words, updates])
    assert after[0] == [*updates, 0, 0, 0, 0, 1, 3]


def _source_file(source):
    import tempfile
    from pathlib import Path

    directory = Path(tempfile.mkdtemp(prefix="word-views-"))
    path = directory / "helpers.metal"
    path.write_text(source, encoding="utf-8")
    return str(path)


def _nodes(root):
    from crosstl.translator.codegen.scalar_wrapper_views import _walk

    return [node for node, _ in _walk(root)]


def _functions(ast):
    from crosstl.translator.ast import FunctionNode

    return [node for node in _nodes(ast) if isinstance(node, FunctionNode)]


# An aggregate can select and advance the backing allocation before a helper
# sees the pointer. MLX adds complex updates to adjacent words this way.
_RECORD_SOURCE = _PRELUDE + """
struct Cursor { device Words* destination; };
float bump(device Words* words, uint index, float value) {
    device atomic<float>* lanes = reinterpret_cast<device atomic<float>*>(words);
    return atomic_fetch_add_explicit(&lanes[index], value, memory_order_relaxed);
}
kernel void update_values(device Words* first [[buffer(0)]],
                          device Words* second [[buffer(1)]],
                          device uint* previous [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    Cursor cursor{first};
    if ((i & 1u) != 0) { cursor.destination = second; }
    cursor.destination += 1;
    uint index = 2 * i;
    float old = bump(cursor.destination, index++, 1.5f);
    previous[2 * i] = as_type<uint>(old);
    previous[2 * i + 1] = as_type<uint>(bump(cursor.destination, index, -2.25f));
}
"""


def _record_request(root, target, *, atomic=True):
    source = _RECORD_SOURCE
    if not atomic:
        source = (
            source.replace("atomic<uint> val;", "uint val;")
            .replace("atomic<float>*", "float*")
            .replace(
                "return atomic_fetch_add_explicit(&lanes[index], value, memory_order_relaxed);",
                "float old = lanes[index]; lanes[index] = old + value; return old;",
            )
        )
    source, descriptor, package = _package(
        root,
        target,
        "uint",
        (1, 1, 1),
        source=source,
        software_subgroups=False,
        index_range_assertions=(
            (
                {
                    "source": "products.metal",
                    "expression": "reference.offset + index",
                    "minimum": 0,
                    "maximum": 8,
                },
            )
            if target == "opengl"
            else ()
        ),
    )
    guard = 0xDEADBEEF
    first = [guard, *(_bits(i / 2) for i in range(8)), guard]
    second = [guard, *(_bits(-10 - i / 2) for i in range(8)), guard]
    previous = [guard] * 10

    def packet():
        return _bound_values(
            descriptor,
            {
                name: {
                    "dtype": "uint32",
                    "shape": [10, 1] if name != "previous" else [10],
                    "values": list(values),
                }
                for name, values in (
                    ("first", first),
                    ("second", second),
                    ("previous", previous),
                )
            },
        )

    inputs = packet()
    for i in range(4):
        dest = second if i % 2 else first
        for lane, delta in enumerate((1.5, -2.25)):
            j = 2 * i + lane
            previous[j] = dest[j + 1]
            value = -10 - j / 2 if i % 2 else j / 2
            dest[j + 1] = _bits(value + delta)
    expected = packet()
    request = build_native_loader_dispatch_request(
        descriptor,
        package,
        inputs,
        expected,
        {"workgroupCount": [4, 1, 1], "workgroupSize": [1, 1, 1]},
        expected_target=target,
    )
    assert not request.execution_plan.diagnostics
    return source, request, expected


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_aggregate_word_atomics_compile_on_the_backing_member(tmp_path, target):
    _, request, _ = _record_request(tmp_path, target)
    generated = request.artifact_path.read_text(encoding="utf-8")
    if target == "directx":
        assert "InterlockedCompareExchange(storage[index0].val" in generated
        assert "InterlockedCompareExchangeFloatBitwise" not in generated
    else:
        for name in ("first", "second"):
            assert f"atomicCompSwap({name}[" in generated
    if shutil.which(TOOLS[target]):
        _compile(generated, target, tmp_path)


@pytest.mark.parametrize("atomic", [False, True])
def test_aggregate_word_views_preserve_old_values_and_both_allocations(
    tmp_path, atomic
):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required word-view execution")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    original, request, expected = _record_request(tmp_path, target, atomic=atomic)
    _execute(
        request,
        expected,
        tmp_path,
        original_source=original,
        original_entry="update_values",
    )


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_aggregate_word_atomics_reject_read_only_storage(tmp_path, target):
    source = _RECORD_SOURCE.replace("device Words*", "const device Words*")
    with pytest.raises(ValueError, match="pointer-contract-mismatch"):
        _translate(tmp_path, source, target)


@pytest.mark.parametrize("target", ["directx", "opengl"])
@pytest.mark.parametrize(
    ("member", "size"), [("uint before; atomic<uint> val;", 2), ("atomic<int> val;", 1)]
)
def test_aggregate_word_atomics_reach_every_word(tmp_path, target, member, size):
    source = _RECORD_SOURCE.replace("atomic<uint> val;", member)
    words = [float(value) for value in range(8)]
    buffers = [("f", words), ("f", words), ("f", [0.0] * 4)]
    first, second, previous = kernel_values(tmp_path, source, target, buffers, 2)

    # Thread 0 starts at the second structure of ``first``, thread 1 two words later in ``second``.
    expected_first, expected_second = list(words), list(words)
    for at, amount in ((size, 1.5), (size + 1, -2.25)):
        expected_first[at] += amount
        expected_second[at + 2] += amount
    assert (first, second) == (expected_first, expected_second)
    assert previous == words[size : size + 4]


@pytest.mark.parametrize("width", [16, 64])
def test_aggregate_word_views_require_a_whole_float(width):
    from crosstl.translator.ast import PointerReinterpretNode
    from crosstl.translator.codegen.resource_aggregates import (
        ResourceAggregateError,
        lower_resource_aggregates,
    )

    ast = parse(crosstl.translate(_source_file(_RECORD_SOURCE), backend="cgl"))
    (view,) = (n for n in ast.walk() if isinstance(n, PointerReinterpretNode))
    view.target_type.pointee_type.size_bits = width
    with pytest.raises(ResourceAggregateError, match="pointer-contract-mismatch"):
        lower_resource_aggregates(ast, storage_word_views=True)
