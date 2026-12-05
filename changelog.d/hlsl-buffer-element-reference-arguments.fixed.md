HLSL output passes an element of a GLSL buffer block (an indexed element, a member, a vector component or a matrix
column) to an `out` or `inout` parameter by copying it into a local, calling, and storing the local back through the
block's byte-address layout. HLSL cannot bind a `RWByteAddressBuffer` load to a reference parameter, so the call was
written with a load as its argument and DXC rejected it. This applies to call statements and to `x = f(...)` and
`T x = f(...)`; a call inside a larger expression, an argument with side effects and a read-only block stay refused with
a typed diagnostic.
