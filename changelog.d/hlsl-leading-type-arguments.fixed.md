HLSL output now drops the leading type arguments of a generic call such as
`bump(vec2, w, w)`, which names the generic's type parameter with its first
argument, and calls the specialization with the value arguments only:
`bump_vec2(w, w)`. It used to pass `vec2` as a value argument, which DXC rejects
as an undeclared identifier (#3549).
