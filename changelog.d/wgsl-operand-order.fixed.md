WGSL output reads a variable before a later operand or argument changes it, as in `--k * 10 + k--` and `f(k, k++)`.
