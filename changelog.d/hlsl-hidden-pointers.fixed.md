HLSL output of a Metal loop whose counter has the name of a pointer parameter,
such as `for (short k = 0; k < 4; ++k)` beside `device float* k`, steps the
counter. It moved the pointer instead, so the loop never ended.
