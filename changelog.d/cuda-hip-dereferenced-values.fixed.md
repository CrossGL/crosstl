CUDA and HIP output know the type of a value read through a pointer: `max(*n, 3)` on integers used `fmaxf`, which
rounds large values, and `*p + *q` and `p->yx` on vectors were written with operators and swizzles that neither
language has. A swizzle that is written through a pointer gets the parentheses it needs, and
`(*p++).yx = v` moves the pointer once (#6366).
