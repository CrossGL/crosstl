"""CUDA and HIP programs whose own names clash with names of CrossGL, or with one another.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

LANGUAGES = (".cu", ".hip")

# A class called like a CrossGL vector, whose members share the names of a vector's components.
TRACER = """
class vec3 {
 public:
  __device__ vec3() {}
  __device__ vec3(float a, float b, float c) { e[0] = a; e[1] = b; e[2] = c; }
  __device__ float x() const { return e[0]; }
  __device__ float y() const { return e[1]; }
  __device__ float operator[](int i) const { return e[i]; }
  __device__ vec3& operator*=(float t) { for (int i = 0; i < 3; ++i) e[i] *= t; return *this; }
  __device__ float length() const { return sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]); }
  float e[3];
};
__device__ vec3 operator+(const vec3& a, const vec3& b) { return vec3(a.e[0] + b.e[0], a.e[1] + b.e[1], a.e[2] + b.e[2]); }
__device__ vec3 operator-(const vec3& a, const vec3& b) { return vec3(a.e[0] - b.e[0], a.e[1] - b.e[1], a.e[2] - b.e[2]); }
__device__ vec3 operator*(float t, const vec3& v) { return vec3(t * v.e[0], t * v.e[1], t * v.e[2]); }
__device__ float dot(const vec3& a, const vec3& b) { return a.e[0] * b.e[0] + a.e[1] * b.e[1] + a.e[2] * b.e[2]; }
struct Ray { vec3 from, along; __device__ vec3 at(float t) const { return from + t * along; } };
struct Hit { float t; vec3 normal; };
class Ball {
 public:
  __device__ Ball() {}
  __device__ Ball(vec3 c, float r) : centre(c), radius(r) {}
  __device__ bool hit(const Ray& ray, float nearest, float farthest, Hit& hit) const;
  vec3 centre;
  float radius;
};
__device__ bool Ball::hit(const Ray& ray, float nearest, float farthest, Hit& hit) const {
  vec3 to = ray.from - centre;
  float a = dot(ray.along, ray.along), b = dot(to, ray.along), c = dot(to, to) - radius * radius;
  float inside = b * b - a * c;
  if (inside <= 0) return false;
  float t = (-b - sqrt(inside)) / a;
  if (t <= nearest || t >= farthest) return false;
  hit.t = t;
  hit.normal = (1.0f / radius) * (ray.at(t) - centre);
  return true;
}
__device__ vec3 shade(const Ray& ray, const Ball* balls, int count) {
  Hit nearest;
  nearest.t = 1e30f;
  bool any = false;
  for (int i = 0; i < count; ++i) {
    Hit t;
    if (balls[i].hit(ray, 0.001f, nearest.t, t)) { any = true; nearest = t; }
  }
  if (!any) return vec3(0, 0, 0);
  vec3 colour = nearest.normal + vec3(1.0, 1.0, 1.0);
  colour *= 0.5f;
  return colour;
}
__global__ void k(float* o) {
  Ball balls[2];
  balls[0] = Ball(vec3(0, 0, -2), 1);
  balls[1] = Ball(vec3(0, -101, -2), 100);
  Ray ray;
  ray.from = vec3(0, 0, 0);
  ray.along = vec3(0, 0, -1);
  vec3 hit = shade(ray, balls, 2);
  ray.along = vec3(0, -4, -4);
  vec3 floor = shade(ray, balls, 2);
  o[0] = hit.x() + 10 * hit.y() + 100 * hit[2];
  o[1] = floor.y() > 0.9f && floor[2] < 0.6f;
  o[2] = (hit + vec3(2, 4, 3)).length() > 5;
  o[3] = sizeof(vec3) + sizeof(Ball);
}
"""

NAMES = """
struct vec3 { float x, y, z; __device__ float sum() const { return x + y + z; } };
typedef struct { int a[2]; } mat2;
typedef int3 ivec3;
__global__ void k(float* o) {
  vec3 v = {1, 2, 3}, w[2] = {{1, 1, 1}, {2, 2, 2}};
  mat2 m;
  m.a[1] = 7;
  ivec3 d = {1, 2, 3};
  o[0] = v.sum() + w[1].sum();
  o[1] = m.a[1] + d.z + sizeof(vec3);
}
"""

# One name for locals of a structure, a float and an integer, each in a scope of its own.
LOCALS = """
struct V { float a; };
__device__ V operator*(float t, const V& v) { return V{t * v.a}; }
__global__ void k(float* o) {
  V r = {0};
  for (int i = 0; i < 2; ++i) {
    V t = {3};
    r.a += t.a;
    {
      float t = i + 1.5f, u = t * 2;
      V w = t * V{2};
      r.a += w.a + u;
      for (int t = 0; t < 2; ++t) r.a += t;
    }
    r.a += t.a;
  }
  int t[2] = {4, 5};
  o[0] = r.a;
  o[1] = t[1] + sizeof(t) / sizeof(t[0]);
}
"""

# Locals and parameters called like the members of their class.
MEMBERS = """
struct Grid {
  int size; float cell;
  __device__ int row(int row) const { return row * size; }
  __device__ float at(int i) const { float cell = this->cell * i; { int size = 2; cell += size; } return cell + size; }
  __device__ float twice(float at) const { float row = this->at(1); for (int size = 0; size < 2; ++size) row += at; return row + this->row(2); }
};
__global__ void k(float* o) {
  Grid g = {4, 0.5f};
  o[0] = g.row(3); o[1] = g.at(3); o[2] = g.twice(10);
}
"""

COMPLEX = """
#include <cuComplex.h>
__global__ void k(float* o) {
  cuFloatComplex a = make_cuFloatComplex(1, 2), b = make_cuFloatComplex(3, -4);
  cuComplex c = cuCmulf(a, b), q = cuCdivf(a, b);
  o[0] = cuCrealf(c); o[1] = cuCimagf(c);
  o[2] = q.x * 5; o[3] = q.y * 5;
  o[4] = cuCabsf(b);
  c = cuCsubf(cuCaddf(a, b), cuConjf(b));
  o[5] = c.x; o[6] = c.y;
  o[7] = cuCabsf(make_cuFloatComplex(3e30f, 4e30f)) / 1e30f;
  o[8] = cuCfmaf(a, b, a).y;
}
"""

HIP_COMPLEX = COMPLEX.replace("cuComplex.h", "hip/hip_complex.h").replace("cu", "hip")

VALUES = [
    (TRACER, LANGUAGES, [105.5, 1, 1, 28]),
    (NAMES, LANGUAGES, [12, 22]),
    (LOCALS, LANGUAGES, [30, 7]),
    (MEMBERS, LANGUAGES, [12, 7.5, 34.5]),
    (COMPLEX, (".cu",), [11, 2, -1, 2, 5, 1, -6, 5, 4]),
    (HIP_COMPLEX, (".hip",), [11, 2, -1, 2, 5, 1, -6, 5, 4]),
]
CASES = [(p, language, v) for p, languages, v in VALUES for language in languages]
IDS = [
    "tracer",
    "tracer",
    "names",
    "names",
    "locals",
    "locals",
    "members",
    "members",
    "complex",
    "complex",
]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("source, suffix, expected", CASES, ids=IDS)
def test_programs_give_the_values_of_cpp(tmp_path, source, suffix, expected, target):
    outputs = [("f", [0.0] * len(expected))]
    values = kernel_values(tmp_path, source, target, outputs, 1, suffix=suffix)[0]
    assert values == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("target", ["metal", "opencl", "rust", "mojo", "cuda", "hip"])
@pytest.mark.parametrize("source, suffix, expected", CASES, ids=IDS)
def test_programs_translate(tmp_path, source, suffix, expected, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    assert crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_single_precision_functions_round_their_argument(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "__global__ void k(float* o, float x) { o[0] = sinf(2 * M_PI * x) + sin(2.0 * x); }"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "sin(f32(" in code or "sin(float(" in code
    assert code.count("sin(") == 2
