WGSL output accepts constants that are infinite or no number, such as `const float FAR = 1.0 / 0.0;` or Metal's `constant float FAR = INFINITY;`. WGSL compilers refused the shader.
