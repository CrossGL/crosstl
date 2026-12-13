HLSL output writes `++` and `--` of a GLSL buffer block element, such as
`counter++` or `values[i]--`, as a load, an addition and a `Store`. It used to
increment the `Load` call, which DXC rejected ("expression is not assignable").
An increment whose value is used, or whose operand has a side effect, is refused.
