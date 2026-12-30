SPIR-V output compared signed numbers as unsigned in `uint(i > (c ? j : 3) ? a : b)`, where the outer conversion decided the type of the literal.
