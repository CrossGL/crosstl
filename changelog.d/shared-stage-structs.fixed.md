GLSL and Metal output for one structure that is both a vertex shader's input and a fragment shader's input now declares
the fragment input. GLSL left it out, and Metal gave it the vertex attribute's index.
