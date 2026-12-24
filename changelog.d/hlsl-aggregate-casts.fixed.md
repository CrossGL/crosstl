HLSL casts to and from arrays and structures convert every component, as DXC
does: `(float[3])x` fills all three elements and `(S)x` every member of `S`,
an instance of a struct template included. They used to set the first element
only. Casts such as `(float[4])v`, `(float4)a` and `(float2)s` now translate
too. A cast whose operand has a side effect, and one with too few components,
is refused.
