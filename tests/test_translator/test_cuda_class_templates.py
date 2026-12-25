"""Class templates of CUDA and HIP programs, and what the structures made from them hold and call.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

VECTORS = """
constexpr int kRows = 2;
struct Particle { float mass; int id; };
template<typename T, int N = 3> struct Vec {
  T v[N];
  static constexpr int size = N;
  __device__ Vec() { for (int i = 0; i < N; ++i) v[i] = T(0); }
  __device__ explicit Vec(T s) { for (int i = 0; i < N; ++i) v[i] = s; }
  __device__ T& operator[](int i) { return v[i]; }
  __device__ const T& operator[](int i) const { return v[i]; }
  __device__ Vec& operator+=(const Vec<T, N>& o) { for (int i = 0; i < N; ++i) v[i] += o.v[i]; return *this; }
  __device__ T sum() const { T s = T(0); for (int i = 0; i < N; ++i) s += v[i]; return s; }
};
template<typename T, int N> __device__ Vec<T, N> operator+(const Vec<T, N>& a, const Vec<T, N>& b) { Vec<T, N> r; for (int i = 0; i < N; ++i) r[i] = a[i] + b[i]; return r; }
template<typename T, int N> __device__ Vec<T, N> operator*(const Vec<T, N>& a, T s) { Vec<T, N> r; for (int i = 0; i < N; ++i) r[i] = a[i] * s; return r; }
template<typename T, int N> __device__ Vec<T, N> operator*(T s, const Vec<T, N>& a) { return a * s; }
template<typename T, int N> __device__ T dot(const Vec<T, N>& a, const Vec<T, N>& b) { T s = T(0); for (int i = 0; i < N; ++i) s += a[i] * b[i]; return s; }
template<typename T, int R, int C> struct Mat { Vec<T, C> rows[R]; __device__ Vec<T, R> mul(const Vec<T, C>& x) const { Vec<T, R> y; for (int i = 0; i < R; ++i) y[i] = dot(rows[i], x); return y; } };
template<typename T> struct Traits { static constexpr int width = 1; __device__ static T one() { return T(1); } };
template<> struct Traits<int> { static constexpr int width = 4; __device__ static int one() { return 7; } };
template<typename T> struct Traits<T*> { static constexpr int width = 8; };
template<typename A, typename B> struct Pair { A first; B second; };
using Vec3f = Vec<float>;
__device__ Pair<Particle, float> make(float m) { Pair<Particle, float> p; p.first.mass = m; p.first.id = 3; p.second = m * 2.0f; return p; }
__global__ void k(float* o, const float* in) {
  Vec3f a(1.5f); Vec<float, 3> b; b[0] = in[0]; b[1] = in[1]; b[2] = in[2];
  auto c = a + b * 2.0f;
  o[0] = c[0]; o[1] = c[1]; o[2] = c.sum();
  c += 3.0f * a;
  o[3] = dot(c, b);
  Mat<float, kRows, 3> m; m.rows[0] = a; m.rows[1] = b;
  Vec<float, kRows> y = m.mul(b);
  o[4] = y[0]; o[5] = y[1];
  o[6] = Vec<float, 2>::size + Traits<float>::width * 10 + Traits<int>::width * 100 + Traits<float*>::width * 1000;
  o[7] = Traits<int>::one() + Traits<float>::one();
  Pair<Particle, float> p = make(in[2]);
  o[8] = p.first.mass + p.second + p.first.id;
  Vec<int, 4> q(5); o[9] = q.sum();
}
"""

STRUCTURES = """
struct In { float x; __device__ In() : x(5.0f) {} };
template<typename T> struct Hold { T t[2]; int k = 7; };
struct Outer { In a; In b[2]; };
template<typename T> struct Base { T b; __device__ T twice() const { return b * T(2); } };
template<typename T> struct Derived : public Base<T> { T c; __device__ T total() const { return this->b + c + this->twice(); } };
template<typename T, typename F> __device__ T apply(T x, F f) { return f(x); }
struct Sq { __device__ float operator()(float x) const { return x * x; } };
template<class T> struct Op { __device__ static T run(T a, T b) { return a + b; } };
template<typename T, typename O> __device__ T fold(const T* p, int n) { T s = T(0); for (int i = 0; i < n; ++i) s = O::run(s, p[i]); return s; }
template<int A, int B> struct Max { static constexpr int value = A > B ? A : B; };
template<typename T, int N> struct Arr { T d[N]; template<int I> __device__ T get() const { return d[I]; } };
template<typename T> __device__ T first(const Arr<T, 2>& a) { return a.d[0]; }
__global__ void k(float* o, const float* in) {
  Outer u; o[0] = u.a.x + u.b[1].x;
  Hold<float> h; h.t[0] = 1; o[1] = h.k + h.t[0];
  Derived<float> d; d.b = in[0]; d.c = in[1]; o[2] = d.total();
  o[3] = apply(in[2], Sq());
  o[4] = fold<float, Op<float>>(in, 3);
  o[5] = Max<3, 9>::value;
  float t[Max<2, 4>::value]; for (int i = 0; i < 4; ++i) t[i] = i; o[6] = t[3];
  Arr<float, 2> q = {{4.0f, 6.0f}}; o[7] = first(q);
  Arr<int, 2> z{{1, 2}}; o[8] = first(z) + z.d[1];
  Hold<In> w; o[9] = w.t[1].x + w.k;
}
"""

LANGUAGES = (".cu", ".hip")


def crossgl(tmp_path, source, suffix, target="cgl"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", LANGUAGES)
@pytest.mark.parametrize("target", ("opengl", "vulkan", "wgsl", "directx"))
@pytest.mark.parametrize(
    "source, expected",
    (
        (VECTORS, [3.5, 5.5, 18.5, 84, 10.5, 21, 8412, 8, 15, 20]),
        (STRUCTURES, [10, 8, 5, 16, 7, 9, 3, 4, 3, 12]),
    ),
    ids=("vectors", "structures"),
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    buffers = [("f", [0.0] * 10), ("f", [1.0, 2.0, 4.0])]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert list(values[0]) == pytest.approx(expected)


@pytest.mark.parametrize("suffix", LANGUAGES)
@pytest.mark.parametrize(
    "target",
    ("metal", "cuda", "hip", "slang", "opencl", "rust", "mojo", "directx", "opengl"),
)
@pytest.mark.parametrize("source", (VECTORS, STRUCTURES), ids=("vectors", "structures"))
def test_every_compute_target_takes_the_structures(tmp_path, source, target, suffix):
    assert crossgl(tmp_path, source, suffix, target)


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_one_structure_for_each_list_of_arguments(tmp_path, suffix):
    source = """
    constexpr int kSize = 4;
    template <typename T, int N = 2 + 2> struct Block { T d[N]; };
    template <typename T> struct Unused { T d; };
    typedef unsigned int word;
    __global__ void k(float* o) {
        Block<float> a; Block<float, 4> b; Block<float, kSize> c; Block<word, 2> d; Block<unsigned int, 2> e;
        a.d[0] = 1.0f; b.d[1] = 2.0f; c.d[2] = 3.0f; d.d[0] = 4u; e.d[1] = 5u;
        b = a; c = b; d = e;
        o[0] = c.d[0] + d.d[1];
    }
    """
    output = crossgl(tmp_path, source, suffix)
    assert output.count("struct Block_") == 2
    assert "struct Block_float_4" in output
    assert "Unused" not in output


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_a_specialization_takes_the_place_of_the_template(tmp_path, suffix):
    source = """
    template <typename T, typename U> struct Pick { float primary; };
    template <typename T> struct Pick<T, T> { float same; };
    template <typename T> struct Pick<T, int> { float integer; };
    template <> struct Pick<char, short> { float both; };
    __global__ void k(float* o) {
        Pick<float, double> a; a.primary = 1.0f;
        Pick<float, float> b; b.same = 2.0f;
        Pick<float, int> c; c.integer = 3.0f;
        Pick<char, short> d; d.both = 4.0f;
        o[0] = a.primary + b.same + c.integer + d.both;
    }
    """
    output = crossgl(tmp_path, source, suffix)
    for name, member in (
        ("Pick_float_double", "primary"),
        ("Pick_float_float", "same"),
        ("Pick_float_int", "integer"),
        ("Pick_char_short", "both"),
    ):
        body = output.split(f"struct {name} {{")[1].split("}")[0]
        assert member in body


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_the_structure_follows_the_types_that_it_holds(tmp_path, suffix):
    source = """
    template <typename T> struct Box { T item; };
    struct Point { float x; };
    struct Scene { Box<Point> box; };
    __global__ void k(float* o) { Scene s; s.box.item.x = 2.0f; o[0] = s.box.item.x; }
    """
    output = crossgl(tmp_path, source, suffix)
    order = [
        output.index(f"struct {name} ") for name in ("Point", "Box_Point", "Scene")
    ]
    assert order == sorted(order)


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_static_member_functions_are_functions_of_the_program(tmp_path, suffix):
    source = """
    struct Shape {
        static constexpr float scale = 2.0f;
        __device__ static float area(float r) { return r * r * scale; }
        __device__ static float twice(float r) { return area(r) + area(r); }
        float r;
        __device__ float own() const { return twice(r); }
    };
    __global__ void k(float* o, const float* in) {
        Shape s; s.r = in[0];
        o[0] = Shape::area(in[1]); o[1] = s.own(); o[2] = s.area(3.0f);
    }
    """
    output = crossgl(tmp_path, source, suffix)
    assert "Shape::" not in output
    values = kernel_values(
        tmp_path,
        source,
        "opengl",
        [("f", [0.0] * 3), ("f", [2.0, 5.0])],
        1,
        suffix=suffix,
    )
    assert list(values[0]) == [50.0, 16.0, 18.0]
