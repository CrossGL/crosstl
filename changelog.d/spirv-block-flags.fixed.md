A `bool` in a SPIR-V buffer or uniform block is true for any nonzero word. Comparisons and conversions used the word itself, so two flags the host set to 1 and 2 were different and `int(flag)` was 2.
