#version 300 es
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 texCoords;
uniform mat4 transform;
out vec2 uv;

void main() {
    uv = texCoords;
    gl_Position = transform * vec4(position, 1.0);
}
