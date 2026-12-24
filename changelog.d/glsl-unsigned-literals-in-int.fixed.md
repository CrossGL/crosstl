GLSL output converts an unsigned literal stored in an `int`, as in `int k[2] = {1, 2u};`. It wrote the literal unchanged, which GLSL rejects.
