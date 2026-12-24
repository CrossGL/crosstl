GLSL output accepts a compound assignment to a `half` or other narrow element
whose index is read from a buffer, such as `out[start[i]] += x`, which it
refused.
