#version 300 es
precision highp float;
uniform sampler2D image;
in vec2 uv;
out vec4 fragColor;

void main() {
    vec4 color = texture(image, uv);
    fragColor = vec4(color.rgb * color.a, color.a);
}
