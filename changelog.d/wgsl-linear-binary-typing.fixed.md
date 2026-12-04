WGSL output types the operands of a long arithmetic chain such as `a + b + c + ...` once per operand. Mixing integer
and float operands used to type every operand twice per level, which made the time exponential in the chain's length
(a minute for 16 terms).
