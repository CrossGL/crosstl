Metal's `for (T *p = a, *q = b; ...)` and `for (int i = 0, seen[2] = {3, 4}; ...)` declare each variable with its own type; before, all but the first lost their `*` or extents. HLSL and GLSL output also compare the pointer of a loop with its end.
`sizeof(float[3])`, `alignof(T[N])` and `auto& e = m.thread_elements()` are read from Metal.
