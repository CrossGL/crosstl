"""Metal structures that hold textures and samplers, for targets whose structures hold only data.

The programs have the forms of the Metal shaders that MaterialX writes.
"""

import re

import pytest

import crosstl
from tools.coverage import validators

_LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_IMAGE = "struct Image { texture2d<float> tex; sampler s; };\n"

MATERIAL = _HEADER + _IMAGE + """
float4 texture(Image image, float2 uv) { return image.tex.sample(image.s, uv, level(0)); }
int2 textureSize(Image image, int lod) { return int2(image.tex.get_width(), image.tex.get_height()); }
struct Context {
  Context(Image base, Image coat, float scale) : base(base), coat(coat), scale(scale) {}
  struct Lobe { float3 weight; float power; };
  Image base; Image coat; float scale;
  float square(float x) { return x * x; }
  float3 square(float3 x) { return x * x; }
  Lobe lobe(float power) { Lobe l; l.weight = float3(1); l.power = power; return l; }
  void look(Image image, float2 uv, thread float4& result) {
    float2 size = float2(textureSize(image, 0));
    result = texture(image, uv / size) * scale;
  }
  float albedo(float3 x) { return albedo(x.x); }
  float albedo(float x) { return texture(coat, float2(x)).x; }
  float4 run(float2 uv) {
    float4 a, b;
    look(base, uv, a);
    look(coat, uv, b);
    Lobe l = lobe(square(clamp(scale, 0.0, 1.0)));
    return a + b * albedo(square(l.weight)) * l.power;
  }
};
kernel void shade(device float4* o [[buffer(0)]], texture2d<float> base_tex [[texture(0)]],
                  sampler base_s [[sampler(0)]], texture2d<float> coat_tex [[texture(1)]],
                  sampler coat_s [[sampler(1)]], uint2 id [[thread_position_in_grid]]) {
  Context context {Image {base_tex, base_s}, Image {coat_tex, coat_s}, 2.0};
  o[id.x] = context.run(float2(id));
}
"""

RETURNED = _HEADER + _IMAGE + """
struct Layers { Image front; Image back; int count; };
Image make(texture2d<float> t, sampler s) { Image i; i.tex = t; i.s = s; return i; }
Layers flipped(Layers l) { Layers r = l; return Layers {r.back, r.front, r.count + 1}; }
Layers both(texture2d<float> a, texture2d<float> b, sampler s) {
  Layers l; l.front = make(a, s); l.back = make(b, s); l.count = 2; return flipped(l);
}
float4 front(thread const Layers& l) { return l.front.tex.read(uint2(l.count, 0)); }
kernel void k(device float4* o [[buffer(0)]], texture2d<float> first [[texture(0)]],
              texture2d<float> second [[texture(1)]]) {
  constexpr sampler s(filter::linear);
  Layers l = both(first, second, s);
  o[0] = front(l);
  Image copy = l.back;
  if (o[0].x > 0) { o[1] = copy.tex.sample(copy.s, float2(0.5), level(0)); }
}
"""

# Other resources: a depth texture with its comparison sampler, a cube, an array, a storage image and buffers.
SCENE = _HEADER + """
struct Shadow { depth2d<float> map; sampler cmp; float bias; };
struct Env { texturecube<float> cube; sampler s; };
struct Scene { Shadow shadow; Env env; texture2d_array<float> layers; texture2d<float, access::write> out; };
struct Args { constant float4* lights; device float4* results; uint count; };
float lit(Shadow s, float3 p) { return s.map.sample_compare(s.cmp, p.xy, p.z - s.bias, level(0)); }
float4 sky(thread const Env& e, float3 d) { return e.cube.sample(e.s, d, level(1)); }
float4 total(Args a) { float4 t = 0; for (uint i = 0; i < a.count; i++) t += a.lights[i]; a.results[0] = t; return t; }
kernel void k(depth2d<float> map [[texture(0)]], texturecube<float> cube [[texture(1)]],
  texture2d_array<float> layers [[texture(2)]], texture2d<float, access::write> out [[texture(3)]],
  sampler cmp [[sampler(0)]], sampler s [[sampler(1)]], constant float4* lights [[buffer(0)]],
  device float4* results [[buffer(1)]], constant uint& n [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  Scene scene { {map, cmp, 0.01}, {cube, s}, layers, out };
  Args args { lights, results, n };
  float4 c = sky(scene.env, float3(id.x, id.y, 1)) * lit(scene.shadow, float3(0.5));
  c += scene.layers.sample(s, float2(0.5), 1, level(0)) + total(args);
  scene.out.write(c, id);
}
"""

CHOSEN = _HEADER + _IMAGE + """
float4 look(Image i) { return i.tex.sample(i.s, float2(0.5), level(0)); }
kernel void k(device float4* o [[buffer(0)]], texture2d<float> a [[texture(0)]], sampler s [[sampler(0)]],
              texture2d<float> b [[texture(1)]],              uint id [[thread_position_in_grid]]) {
  Image i = Image {a, s};
  if (id > 3) { i = Image {b, s}; }
  o[id] = look(i);
}
"""

DATA_ONLY = _HEADER + """
struct Pair { float a; float b; };
float sum(Pair p) { return p.a + p.b; }
kernel void k(device float* o [[buffer(0)]]) { Pair p {1, 2}; o[0] = sum(p); }
"""


def _translated(tmp_path, source, target):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _accepted(target, code):
    language = _LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"no compiler for {target}")
    result = validators.validate(language, code, "compute")
    assert result.accepted, result.log


@pytest.mark.parametrize("target", _LANGUAGES)
@pytest.mark.parametrize(
    "source", [MATERIAL, RETURNED, SCENE], ids=["material", "returned", "scene"]
)
def test_structures_of_textures_and_samplers(tmp_path, source, target):
    _accepted(target, _translated(tmp_path, source, target))


@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_each_call_passes_the_textures_of_its_argument(tmp_path, target):
    code = _translated(tmp_path, MATERIAL, target)
    # `look` takes the rest of the context, both images' resources where it uses them, and the image itself.
    calls = re.findall(r"Context__look\(([^;]*)\);", code)
    first, second = [call for call in calls if "{" not in call and ":" not in call][-2:]
    assert "self_base_tex, self_base_s" in first and "self_coat" not in first
    assert "self_coat_tex, self_coat_s" in second and "self_base" not in second
    assert "base_tex, base_s, coat_tex, coat_s" in code
    # The structure of the images is gone, and the context keeps its number.
    assert "struct Image" not in code
    assert re.search(r"struct Context\s*\{\s*(float scale;|scale: f32,?)\s*\}", code)


@pytest.mark.parametrize("target", ["directx", "wgsl"])
def test_what_a_function_returns_names_the_textures_of_its_arguments(tmp_path, target):
    code = _translated(tmp_path, RETURNED, target)
    # The layers were flipped, so the front one is the second texture and the back one the first.
    assert re.search(r"front\(l, second\)", code), code
    assert re.search(r"first\.SampleLevel\(|textureSampleLevel\(first,", code), code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl"])
def test_a_texture_chosen_while_the_program_runs_is_refused(tmp_path, target):
    with pytest.raises(Exception, match="sampler, texture or image inside a struct"):
        _translated(tmp_path, CHOSEN, target)


def test_structures_of_data_stay_as_they_are(tmp_path):
    code = _translated(tmp_path, DATA_ONLY, "directx")
    assert "float sum(Pair p)" in code


def test_metal_keeps_the_structures(tmp_path):
    code = _translated(tmp_path, RETURNED, "metal")
    assert re.search(r"struct Image\s*\{\s*texture2d<float", code)
