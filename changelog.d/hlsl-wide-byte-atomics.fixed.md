HLSL output refuses a `float`, `bool` or vector value in the 64-bit atomics of a
byte-address buffer, such as `InterlockedAdd64`, a wrong argument count and a
read-only buffer, as it does for the 32-bit ones. DXC converts such a value
without a warning.
