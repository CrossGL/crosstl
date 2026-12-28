"""MAX memory barriers preserve shared addresses, scope and 64-bit phase tokens."""

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused
from crosstl.translator.refusals import MojoRefusal
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError


def _native(tmp_path, body, element="UInt64", *, target="cgl", helpers=""):
    path = tmp_path / "barrier.mojo"
    path.write_text(
        "from std.memory import stack_allocation\n"
        "from max.gpu.memory import AddressSpace\n"
        "from max.gpu import global_idx\n"
        "from max.gpu.sync import *\n"
        + helpers
        + "def probe(outp: UnsafePointer[UInt64, MutAnyOrigin]):\n"
        "    var i: Int = global_idx.x\n"
        f"    var tile = stack_allocation[2, {element}, address_space=AddressSpace.SHARED]()\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
        + "    outp[i] = 1\n",
        encoding="utf-8",
    )
    return crosstl.translate(path, backend=target, format_output=False)


def _target(tmp_path, call, declaration="shared uint64_t tile[2];", target="mojo"):
    path = tmp_path / "barrier.cgl"
    path.write_text(
        f"""shader Barrier {{
    compute {{
        {declaration}
        buffer uint64_t* values;
        void main() {{ {call}; values[0] = 1ul; }}
    }}
}}""",
        encoding="utf-8",
    )
    return crosstl.translate(path, target, format_output=False)


@pytest.mark.parametrize(
    "statement,cgl,mojo",
    [
        (
            "mbarrier_init(tile, 32)",
            "mbarrier_init(&tile[0], 32)",
            "mbarrier_init(tile, Int32(32))",
        ),
        (
            "mbarrier_init(num_threads=1, shared_mem=tile + 1)",
            "mbarrier_init(&tile[1], 1)",
            "mbarrier_init(",
        ),
        (
            "async_copy_arrive(tile)",
            "async_copy_arrive(&tile[0])",
            "async_copy_arrive(tile)",
        ),
        (
            "async_copy_arrive[noinc=True](tile)",
            "async_copy_arrive(&tile[0], true)",
            "async_copy_arrive[noinc=True](tile)",
        ),
        (
            "mbarrier_arrive_expect_tx_shared(tile, 128)",
            "mbarrier_arrive_expect_tx_shared(&tile[0], 128)",
            "mbarrier_arrive_expect_tx_shared(tile, Int32(128))",
        ),
        (
            "var token: UInt64 = mbarrier_arrive_expect_tx_relaxed(tile, 128)",
            "uint64_t token = mbarrier_arrive_expect_tx_relaxed(&tile[0], 128)",
            "mbarrier_arrive_expect_tx_relaxed(tile, Int32(128))",
        ),
        (
            "mbarrier_try_wait_parity_shared(tile, 1, 128)",
            "mbarrier_try_wait_parity_shared(&tile[0], 1, 128)",
            "mbarrier_try_wait_parity_shared(tile, Int32(1), Int32(128))",
        ),
        (
            "umma_arrive_leader_cta(tile)",
            "umma_arrive_leader_cta(&tile[0])",
            "umma_arrive_leader_cta(tile)",
        ),
        (
            "umma_arrive_peer_cta(tile)",
            "umma_arrive_peer_cta(&tile[0])",
            "umma_arrive_peer_cta(tile)",
        ),
    ],
)
def test_memory_barrier_round_trip(tmp_path, statement, cgl, mojo):
    imported = _native(tmp_path, statement)
    assert cgl + ";" in imported
    native = _native(tmp_path, statement, target="mojo")
    assert "stack_allocation[2, UInt64, address_space=AddressSpace.SHARED]()" in native
    assert mojo in native
    assert "from max.gpu.sync import " in native


def test_signed_phase_token_survives_an_explicit_int_annotation_and_helper(tmp_path):
    body = """var token: Int = mbarrier_arrive(tile)
var ok: Bool = mbarrier_test_wait(tile, keep(token))"""
    helpers = "def keep(token: Int) -> Int:\n    return token\n\n"
    imported = _native(tmp_path, body, helpers=helpers)
    assert "int64_t token = mbarrier_arrive(&tile[0])" in imported
    assert "mbarrier_test_wait(&tile[0], keep(token))" in imported
    native = _native(tmp_path, body, target="mojo", helpers=helpers)
    assert "Int64(mbarrier_arrive(tile))" in native
    assert "mbarrier_test_wait(tile, Int(keep(token)))" in native


@pytest.mark.parametrize(
    "body,kind",
    [
        ("mbarrier_init(tile, 32)", "Float32"),
        ("mbarrier_init(outp, 32)", "UInt64"),
        ("mbarrier_arrive(tile, 2)", "UInt64"),
        ("mbarrier_try_wait_parity_shared(tile, 1)", "UInt64"),
        ("mbarrier_arrive_expect_tx_relaxed[scope=Scope.CLUSTER](tile, 1)", "UInt64"),
        ("async_copy_arrive[noinc=i](tile)", "UInt64"),
        ("mbarrier_init(tile, 1, num_threads=2)", "UInt64"),
    ],
)
def test_import_rejects_an_invalid_address_or_unsupported_parameters(
    tmp_path, body, kind
):
    with pytest.raises(MojoImportRefused):
        _native(tmp_path, body, kind)


@pytest.mark.parametrize(
    "call",
    [
        "mbarrier_init(&values[0], 32)",
        "mbarrier_init(&tile[0], 0)",
        "mbarrier_arrive(&tile[0], 2)",
        "mbarrier_arrive()",
        "mbarrier_test_wait(&tile[0], true)",
        "mbarrier_try_wait_parity_shared(&tile[0], 2, 128)",
        "mbarrier_arrive_expect_tx_shared(&tile[0], -7)",
        "async_copy_arrive(&tile[0], 1)",
    ],
)
def test_output_requires_a_shared_word_and_valid_operands(tmp_path, call):
    with pytest.raises(MojoRefusal, match=call.split("(")[0]):
        _target(tmp_path, call)


def test_shared_storage_is_a_full_word(tmp_path):
    with pytest.raises(MojoRefusal, match="64-bit"):
        _target(tmp_path, "mbarrier_init(&tile[0], 1)", "shared float tile[2];")
    with pytest.raises(UndeclaredFunctionError, match="mbarrier_init"):
        _target(tmp_path, "mbarrier_init(&tile[0], 1)", target="glsl")
