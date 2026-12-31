"""Pointers to local variables that are null at first, choose between variables, or are passed to helpers as null.

The expected values are those of the same code compiled as C++.
"""

import re

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics.chosen_locals import gather_chosen_locals
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

PROGRAMS = {
    "null until a condition holds": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3};
  thread float* r = nullptr;
  if (i > 1) r = v + 1;
  out[i] = r ? r[1] : -1.0;
}
""",
        [-1.0, -1.0, 3.0, 3.0],
    ),
    "one of two arrays, stepped": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3}, w[2] = {8, 9};
  thread float* r = i > 1 ? v : w;
  if (i == 3) r += 1;
  *r = 5;
  out[i] = r[0] + v[0] + w[1];
}
""",
        [15.0, 15.0, 19.0, 15.0],
    ),
    "null passed to a helper": (
        """
static float take(thread float* p) { if (p == nullptr) return 7; return p[1]; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3};
  thread float* r = nullptr;
  if (i > 1) r = v + 1;
  out[i] = take(r) + take(nullptr) + take(v);
}
""",
        [16.0, 16.0, 12.0, 12.0],
    ),
    "one of two structures": (
        """
static float last(thread const float* a, int n, thread float* extra) { if (extra) *extra = a[n - 1]; return a[0]; }
static void step(thread float* from, thread float* to) {
  thread float *x = from, *y = to;
  for (int k = 0; k < 2; ++k) { for (int j = 0; j < 4; ++j) y[j] = x[j] + x[(j + 1) % 4] + k; thread float* t = x; x = y; y = t; }
}
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float a[4] = {1, 2, 3, 4}, b[4], c[4] = {5, 6};
  thread float *cur = a, *next = b;
  for (uint s = 0; s < 2 + i; ++s) {
    for (int j = 0; j < 4; ++j) next[j] = cur[j] + cur[(j + 1) % 4];
    thread float* t = cur; cur = next; next = t;
  }
  float e = 0;
  step(c, b);
  float r = last(cur, 4, &e);
  r += last(next, 4, nullptr);
  out[i] = r + e + c[1] + b[2];
}
""",
        [34.0, 31.0, 98.0, 67.0],
    ),
    "an array it may leave alone": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3};
  thread float* r = v;
  if (i > 1) r = v + 1;
  out[i] = r[1];
}
""",
        [2.0, 2.0, 3.0, 3.0],
    ),
    "arrays swapped by their pointers": (
        """
struct S { float a; float b; };
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  S s = {1, 2}; S t = {3, 4};
  thread S* p = &s;
  if (i & 1) p = &t;
  p->a += 10;
  out[i] = p->a + p->b + s.a;
}
""",
        [24.0, 18.0, 24.0, 18.0],
    ),
    "two ends that meet": (
        """
static int count(thread const uchar* p, thread const uchar* end) { int n = 0; while (p != end) n += *p++; return n; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  uchar text[12] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1}; uchar other[2] = {40, 50};
  thread uchar* p = i & 1 ? text : other;
  thread uchar* q = i & 1 ? text + 11 : &other[1];
  int span = int(q - p), n = count(p, q);
  while (p < q) { uchar t = *p; *p++ = *q; *q-- = t; }
  int x = 0, y = 7; thread int* z = &x; *z = 4; if (i > 1) z = &y; (*z)++;
  out[i] = span * 1000 + n + text[0] * 0.5f + other[0] * 0.25f + x + y * 0.125f;
}
""",
        [1062.875, 11063.375, 1062.0, 11062.5],
    ),
    "bytes and shorts that pointers reach": (
        """
static int total(thread const uchar* v, int n) { int s = 0; for (int i = 0; i < n; ++i) s += v[i]; return s; }
static int moved(thread short* v, thread short* w, int n) { if (n > 2) v = w + 1; return v[0]; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  uchar a[4] = {1, 2, 3, 4}, b[4] = {250, 251, 252, 253}, c[2] = {9, 8};
  short e[3] = {-1, -2, -3}, f[3] = {7, 8, 9};
  thread uchar* now = a;
  if (i > 1) now = b;
  thread uchar* both[2] = {a, c};
  both[1] = i & 1 ? b + 1 : c;
  now[1] += 7;
  out[i] = total(i & 2 ? a : b, 3) + both[1][0] + now[1] + moved(e, f, int(i));
}
""",
        [770.0, 1012.0, 16.0, 18.0],
    ),
    "a structure tested and kept": (
        """
struct Hit { float t; int id; };
static bool closer(thread Hit* best, thread const Hit* other) { return other && (!best || other->t < best->t); }
static void note(int id, thread Hit* hit) { if (hit == nullptr) return; hit->id += id; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Hit first = {3.0f - float(i), 1}, second; second.t = 1.5; second.id = 2;
  thread Hit* best = nullptr;
  if (i != 3) { thread Hit* h = &first; if (closer(best, h)) best = h; }
  if (closer(best, &second)) best = &second;
  if (closer(best, nullptr)) best = nullptr;
  note(10, best); note(100, nullptr); note(20, &first);
  out[i] = best->t * 100 + best->id + first.id * 0.125f;
}
""",
        [164.625, 164.625, 134.875, 164.625],
    ),
    "one array from two starts": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[6] = {1, 2, 3, 4, 5, 6}; thread float* p;
  if (i > 1) p = v + i; else p = &v[1];
  p[0] += 1; out[i] = p[0] + p[1] + (p - v);
}
""",
        [7.0, 7.0, 10.0, 13.0],
    ),
    "a pointer from a helper, passed by reference": (
        """
static void pick(thread float*& p, thread float* a, thread float* b, bool c) { p = c ? a : b; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3}, w[2] = {8, 9}; thread float* r = nullptr; pick(r, v, w, i > 1); out[i] = r[1];
}
""",
        [9.0, 9.0, 2.0, 2.0],
    ),
    "a pointer that a helper returns": (
        """
static thread float* pick(thread float* a, thread float* b, bool c) { return c ? a : b; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3}, w[2] = {8, 9}; thread float* r = pick(v, w, i > 1); *r += 1; out[i] = r[0] + v[0] * 10 + w[0] * 100;
}
""",
        [919.0, 919.0, 822.0, 822.0],
    ),
    "a list whose links are indices": (
        """
struct Node { float v; int next; };
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Node n[4] = {{1, 2}, {2, 3}, {3, 1}, {4, -1}}; thread Node* p = &n[0]; float s = 0; int guard_ = 0;
  while (p && guard_++ < 8) { s = s * 10 + p->v; p = p->next < 0 ? nullptr : &n[p->next]; if (guard_ > int(i) + 1) break; }
  out[i] = s;
}
""",
        [13.0, 132.0, 1324.0, 1324.0],
    ),
    "arrays declared in a loop": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float s = 0;
  for (uint n = 0; n <= i; ++n) {
    float a[2] = {float(n), 1}; float b[2] = {5, 6}; thread float* p = n % 2 ? a : b;
    p[1] += 2; { float a = 3; thread float* q = &a; if (n > 1) q = &s; *q += 1; s += a; }
    s += a[1] + b[1] * 2 + *p;
  }
  out[i] = s;
}
""",
        [26.0, 46.0, 72.0, 94.0],
    ),
    "two pointers through two helpers": (
        """
static float total(thread const float* p, int n) { float s = 0; for (int j = 0; j < n; ++j) s += p[j]; return s; }
static float both(thread const float* p, thread const float* q, int n) { return total(p, n) * 10 + (q ? total(q, n) : 0); }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float a[2] = {1, 2}, b[4] = {3, 4, 5, 6}; thread const float* p = i & 1 ? a : b; if (i > 1) ++p;
  out[i] = both(p, nullptr, 1) + both(a, p, 1) + both(b + 1, a, 2);
}
""",
        [136.0, 114.0, 147.0, 125.0],
    ),
    "an array of pointers": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float a = 1, b = 2; thread float* p[2] = {&a, &b}; *p[i & 1] = 9; out[i] = a * 10 + b;
}
""",
        [92.0, 19.0, 92.0, 19.0],
    ),
    "a cursor that helpers move": (
        """
static float next(thread const float*& p) { return *p++; }
static float two(thread const float*& q) { float a = next(q); return a * 10 + next(q); }
static void skip(thread const float*& p, thread const float* end) { if (p + 1 < end) ++p; else p = nullptr; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[5] = {1, 2, 3, 4, 5}; thread const float* p = v + min(i, 1u); float s = two(p); skip(p, v + 4);
  out[i] = s * 10 + (p ? *p : 0);
}
""",
        [124.0, 230.0, 230.0, 230.0],
    ),
    "structures sorted by their pointers": (
        """
struct Item { float key; int id; };
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Item a = {3, 1}, b = {1, 2}, c = {2, 3}; Item more[2] = {{5, 4}, {0, 5}};
  thread Item* p[5] = {&a, &b, &c, more, &more[1]}; thread Item* last[3] = {&a};
  for (int j = 0; j < 4; ++j) for (int m = 0; m < 4 - j; ++m) if (p[m]->key > p[m + 1]->key) { thread Item* t = p[m]; p[m] = p[m + 1]; p[m + 1] = t; }
  if (i > 1) last[1] = p[i]; p[0]->key += 7;
  out[i] = p[i]->id * 100 + (last[1] ? last[1]->key : 50) + (last[2] == nullptr) + more[1].key;
}
""",
        [558.0, 258.0, 310.0, 111.0],
    ),
    "swapped rows": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float m[2][4] = {{1, 2, 3, 4}, {0, 0, 0, 0}};
  thread float* now = m[0]; thread float* next = m[1];
  for (uint s = 0; s < i + 1; ++s) {
    for (int j = 0; j < 4; ++j) next[j] = now[j] + now[(j + 1) & 3];
    thread float* t = now; now = next; next = t;
  }
  out[i] = now[0] + 100 * now[3];
}
""",
        [503.0, 808.0, 1620.0, 3644.0],
    ),
    "swapped rows of group memory": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup float m[2][4];
  for (int j = 0; j < 4; ++j) m[0][j] = j + 1;
  threadgroup float* now = m[0]; threadgroup float* next = m[1];
  for (uint s = 0; s < i + 1; ++s) {
    for (int j = 0; j < 4; ++j) next[j] = now[j] + now[(j + 1) & 3];
    threadgroup float* t = now; now = next; next = t;
  }
  out[i] = now[0] + 100 * now[3];
}
""",
        [503.0, 808.0, 1620.0, 3644.0],
    ),
    "a row or another array": (
        """
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float m[2][3] = {{1, 2, 3}, {4, 5, 6}}, z[3] = {0, 0, 7};
  thread float* p = i < 2 ? m[i] : z;
  if (i == 3) p = nullptr;
  if (p) p[1] = 50;
  out[i] = p != nullptr ? p[2] + m[1][1] : -5;
}
""",
        [8.0, 56.0, 12.0, -5.0],
    ),
    "a group array passed as a whole": (
        """
void add(threadgroup const float (&m)[8], thread float& t) { t += m[7]; }
kernel void k(device float* out [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup float m[8], z[4];
  for (int j = 0; j < 4; ++j) { m[j] = j + 1; m[j + 4] = 10 * j; z[j] = 7 + j; }
  threadgroup float* p = i > 1 ? m + (i & 1) : z;
  p[1] += 100;
  float t = 0;
  add(m, t);
  out[i] = p[1] + m[1] + z[1] + t;
}
""",
        [248.0, 248.0, 242.0, 143.0],
    ),
    "a choice passed to a helper": (
        """
void put(thread float* p, int n) { for (int j = 0; j < n; ++j) p[j] += n; }
float both(thread const float* a, thread const float* b) { return a[1] * 100 + (b ? b[0] : 0.5f); }
float deep(thread const float* p, thread const float* q) { return both(p + 1, q); }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float m[3] = {1, 2, 3}, z[4] = {9, 8, 7, 6}, o[2] = {5, 4};
  put(i > 1 ? m : z, 3);
  put(i & 1 ? o : z + 2, 2);
  out[i] = deep(i > 0 ? m : z, i > 1 ? o : nullptr) * 1000 + z[3] * 10 + o[1];
}
""",
        [1200584.0, 300566.0, 605084.0, 607066.0],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("program", PROGRAMS)
def test_a_pointer_to_a_local_variable_reads_what_it_points_at(
    tmp_path, program, target
):
    source, expected = PROGRAMS[program]
    values = kernel_values(tmp_path, source, target, [("f", [0.0] * 4)], 4)
    assert values[0] == expected


@pytest.mark.parametrize("target", ["metal", "cuda", "rust"])
@pytest.mark.parametrize("program", PROGRAMS)
def test_other_languages_accept_the_pointers(tmp_path, program, target):
    path = tmp_path / "kernel.metal"
    path.write_text(PROGRAMS[program][0])
    code = crosstl.translate(str(path), backend=target)
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log + code


def test_metal_keeps_the_width_of_what_a_pointer_reaches(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(PROGRAMS["bytes and shorts that pointers reach"][0])
    code = crosstl.translate(str(path), backend="metal")
    assert re.findall(r"^ *(\w+) (\w)\[\d\] =", code, re.M) == [
        *(("uchar", "a"), ("uchar", "b"), ("uchar", "c")),
        *(("short", "e"), ("short", "f")),
    ]


CUDA = """
__device__ float last(const float* a, int n, float* extra) {
  if (extra) *extra = a[n - 1];
  return a[0];
}
__global__ void k(float* out) {
  int i = threadIdx.x;
  float a[4] = {1, 2, 3, 4}, b[4];
  float *now = a, *next = b;
  for (int s = 0; s < 3; ++s) {
    for (int j = 0; j < 4; ++j) next[j] = now[j] + now[(j + 1) % 4];
    float* t = now; now = next; next = t;
  }
  float e = 0;
  out[i] = last(now, 4, &e) + last(next, 4, nullptr) + e;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_cuda_kernels_swap_local_arrays(tmp_path, target):
    values = kernel_values(tmp_path, CUDA, target, [("f", [0.0])], 1, ".cu")
    assert values[0] == [44.0]


# One call passes the pointer itself. The other two pass indices into
# different sets of local arrays. Keep the ordinary function and both forms.
MIXED = """
static int first(thread const int* p) { return p ? p[0] : -1; }
static int encode(int x) { return 2 * x + 1; }
kernel void k(device int* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    int a[2] = {1, 2}, b[3] = {3, 4, 5}, c[4] = {6, 7, 8, 9}, direct[2] = {10, 11};
    thread int* left = (i & 1) ? a : b;
    thread int* right = i >= 2 ? c : nullptr;
    out[i + 1] = encode(100 * first(left) + 10 * first(right) + first(direct));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_helper_has_a_plain_call_and_two_different_array_shapes(tmp_path, target):
    before = [701, -20, -20, -20, -20, 171, -16]
    (actual,) = kernel_values(tmp_path, MIXED, target, [("i", before)], 4)
    assert list(actual) == [701, 601, 201, 741, 341, 171, -16]


# The helper adds to the variable that its pointer reads.
ALIASED = """
static void add(thread const float* p, thread float& total) { total += p[0]; total += p[0]; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v[3] = {1, 2, 3}, w[2] = {8, 9};
  thread float* r = i > 1 ? v : w;
  add(r, v[0]);
  out[i] = v[0];
}
"""


@pytest.mark.parametrize("target", [*VALUE_TARGETS, "rust"])
def test_a_pointer_to_what_is_also_passed_by_reference_is_refused(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(ALIASED)
    with pytest.raises((ValueError, NotImplementedError)):
        crosstl.translate(str(path), backend=target)


NAMES = """
shader NullArgument {
    int take(int* p) { return 7; }
    int readValue(bool enabled) {
        int value = 1;
        int* current = &value;
        int* saved = nullptr;
        int n = take(ARGUMENT);
        STATEMENT
        return n;
    }
    compute {
        layout(local_size_x=1) in;
        buffer int* values;
        void main() { values[0] = readValue(true); }
    }
}
"""


def _passing(argument="saved", statement=""):
    return parse(NAMES.replace("ARGUMENT", argument).replace("STATEMENT", statement))


def test_a_named_pointer_alone_does_not_copy_every_function():
    program = _passing()
    original = [f.body for f in program.functions]
    gather_chosen_locals(program, "vulkan")
    assert len(program.functions) == len(original)
    assert all(f.body is body for f, body in zip(program.functions, original))


@pytest.mark.parametrize("argument", ["nullptr", "0", "cast"])
def test_a_null_argument_still_selects_a_specialization(argument):
    program = _passing("0" if argument == "cast" else argument)
    take, caller = program.functions
    call = next(n for n in caller.body.walk() if isinstance(n, A.FunctionCallNode))
    if argument == "cast":
        call.arguments[0] = A.PointerReinterpretNode(
            call.arguments[0], take.parameters[0].param_type
        )
    gather_chosen_locals(program, "vulkan")
    specialized, caller = program.functions
    call = next(n for n in caller.body.walk() if isinstance(n, A.FunctionCallNode))
    assert not specialized.parameters and not call.arguments
    assert call.function.name == specialized.name


@pytest.mark.parametrize(
    "statement",
    [
        "if (current) n++;",
        "n += current ? 1 : 0;",
        "if (!current) n++;",
        "if (current == nullptr) n++;",
        "if (nullptr != current) n++;",
        "if (current && enabled) n++;",
        "if (enabled || current) n++;",
    ],
)
def test_a_named_null_argument_keeps_other_pointer_tests(statement):
    program = _passing(statement=statement)
    caller = program.functions[1]

    def reads_current():
        return any(
            isinstance(n, A.IdentifierNode) and n.name == "current"
            for n in caller.body.walk()
        )

    assert reads_current()
    gather_chosen_locals(program, "vulkan")
    assert not reads_current()
