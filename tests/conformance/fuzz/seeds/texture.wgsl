@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var filtering: sampler;

@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let color = textureSample(tex, filtering, uv);
    return vec4<f32>(color.rgb * color.a, color.a);
}
