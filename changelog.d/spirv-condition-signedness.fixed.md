SPIR-V output compares signed numbers as signed when the result is stored in an unsigned variable, as in
`uint v = (min(i, j) & -1) < k ? 1 : 0`.
