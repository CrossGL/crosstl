A vector member or swizzle and a subscript of an assignment result now evaluate their indices only once in SPIR-V. Reading the result of a write selects the same element that was written.
