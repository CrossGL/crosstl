WebGL output accepts `half`, `min16float` and `float16_t` values, which it refused. GLSL ES 3.00 has no `findMSB`, so the helper that rounds to 16 bits finds the leading bit itself.
