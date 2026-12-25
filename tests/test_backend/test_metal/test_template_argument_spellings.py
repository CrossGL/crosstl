"""Template arguments written as constants, enumerators, trait results and synonyms of one type."""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.builtin_type_spellings import canonical_builtin_type

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


MODES = """\
constant constexpr static uint32_t N = 64;
namespace lib { enum class Mode { rows, cols = 4, depth }; }
using namespace lib;
template <int B, Mode M, typename T> inline bool g(T x) {
  if constexpr (M == Mode::rows) { return x > T(B); }
  else if constexpr (M == Mode::depth) { return x == T(B); }
  else { return x < T(B); }
}
"""


def test_program_constants_and_enumerators_are_template_arguments(tmp_path):
    output = _translate(
        tmp_path,
        MODES + """\
        kernel void k(device float* o [[buffer(0)]]) {
          if (g<N, Mode::rows>(o[0])) o[1] = g<3, lib::Mode::cols>(o[0]);
          if (g<3, Mode::cols>(o[2])) o[3] = g<N - 1, Mode::depth>(o[0]);
        }
        """,
    )

    assert output.count("return x > float(64);") == 1
    # Both spellings of the enumerator name one specialization.
    assert output.count("return x < float(3);") == 1
    assert output.count("return x == float(63);") == 1


def test_a_template_argument_no_declaration_gives_a_value_is_refused(tmp_path):
    with pytest.raises(ValueError, match="remains dependent on Mode, other"):
        _translate(
            tmp_path,
            MODES + "kernel void k(device float* o [[buffer(0)]])"
            " { if (g<3, Mode::other>(o[0])) o[1] = 1; }",
        )


@pytest.mark.parametrize("declared", ["uint32_t", "unsigned", "unsigned int", "uint"])
def test_a_program_constant_types_a_call_argument(tmp_path, declared):
    output = _translate(
        tmp_path,
        f"""\
        namespace lib {{ constant constexpr {declared} lanes = 32; }}
        using lib::lanes;
        template <typename I> struct Params {{ I stride; }};
        template <typename I> I at(constant Params<I>& p, uint32_t lane) {{ return p.stride * I(lane); }}
        kernel void k(constant Params<long>& p [[buffer(0)]], device long* o [[buffer(1)]],
                      uint3 t [[thread_position_in_grid]]) {{ o[t.x] = at(p, t.y * lanes + t.x); }}
        """,
    )

    assert "o[t.x] = at_long(p, t.y * lanes + t.x);" in output


def test_a_local_that_hides_a_program_constant_keeps_its_own_type(tmp_path):
    output = _translate(
        tmp_path,
        """\
        constant constexpr uint lanes = 32;
        template <typename T> T twice(T x) { return x + x; }
        kernel void k(device float* o [[buffer(0)]]) { float lanes = o[0]; o[1] = twice(lanes); }
        """,
    )

    assert "o[1] = twice_float(lanes);" in output


def test_signedness_traits_name_the_type_of_the_same_size(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename I>
        kernel void k(device float* o [[buffer(0)]], constant vec<make_signed_t<I>, 4>& s [[buffer(1)]],
                      device make_unsigned_t<I>* u [[buffer(2)]], uint i [[thread_position_in_grid]]) {
          using S = typename metal::make_signed<I>::type;
          S d = S(i) - s.w;
          if (d < 0) { o[i] = float(d); u[i] = 1; }
        }
        template [[host_name("k1")]] kernel void k<uint>(device float*, constant int4&, device uint*, uint);
        """,
    )

    assert "constant int4& s [[buffer(1)]]" in output
    assert "device uint* u [[buffer(2)]]" in output
    assert "int d = int(i) - s.w;" in output


def test_a_trait_the_source_declares_is_its_own(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename T> using make_signed_t = float;
        template <typename T> kernel void k(device make_signed_t<T>* o [[buffer(0)]]) { o[0] = 1.5f; }
        template [[host_name("k1")]] kernel void k<uint>(device float*);
        """,
    )

    assert "device float* o [[buffer(0)]]" in output


def test_a_vector_spelled_either_way_selects_its_specialization(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename T> struct Atomic {};
        template <typename T> using Atomic_t = typename Atomic<T>::type;
        template <> struct Atomic<uint> {
          using type = atomic<uint>;
          static inline void add(device type* d, long o, uint v) { atomic_fetch_add_explicit(d + o, v, memory_order_relaxed); }
        };
        template <> struct Atomic<float2> {
          using type = atomic<float>;
          static inline void add(device type* d, long o, float2 v) {
            auto p = d + (o << 1);
            atomic_fetch_add_explicit(p + 0, v.x, memory_order_relaxed);
            atomic_fetch_add_explicit(p + 1, v.y, memory_order_relaxed);
          }
        };
        template <typename T> struct Apply {
          static inline void run(device T* o, long k, T v) { Atomic<T>::add(reinterpret_cast<device Atomic_t<T>*>(o), k, v); }
        };
        template <typename T> kernel void k(device T* o [[buffer(0)]], constant T* v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
          Apply<T>::run(o, i, v[i]);
        }
        template [[host_name("k1")]] kernel void k<uint32_t>(device uint32_t*, constant uint32_t*, uint);
        template [[host_name("k2")]] kernel void k<float2>(device float2*, constant float2*, uint);
        """,
    )

    assert output.count("atomic_fetch_add_explicit(") == 3
    assert "(&p[1]), v.y, memory_order_relaxed);" in output


@pytest.mark.parametrize(
    ("written", "spelled"),
    [
        ("vec<float,2>", "float2"),
        ("metal::vec<uint32_t, 3>", "uint3"),
        ("vec<unsigned int, 4>", "uint4"),
        ("unsigned", "uint"),
        ("int64_t", "long"),
        ("lib::vec<float, 2>", "lib::vec<float, 2>"),
        ("vec<T, 2>", "vec<T, 2>"),
        ("Pair<vec<half,2>,int>", "Pair<half2,int>"),
    ],
)
def test_canonical_builtin_types(written, spelled):
    assert canonical_builtin_type(written) == spelled
