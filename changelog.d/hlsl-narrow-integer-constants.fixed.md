HLSL output now spells explicit conversions such as `uint16_t(70003u)` as casts so DXC accepts them with warnings treated as errors.
