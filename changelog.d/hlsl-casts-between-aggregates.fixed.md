HLSL casts between vectors, matrices, arrays and structures, such as
`(float[4])v`, `(float4)a` and `(float2)s`, convert every component as DXC
does. A cast to an instance of a struct template fills every member. A cast
whose operand has a side effect, and one with too few components, is refused.
