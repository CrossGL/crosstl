HLSL `Load<S>` and `Store<S>` of a structure in a byte-address buffer translate, as
word accesses of its members. The texture subscripts `texture.mips[level][position]`
and `texture.sample[index][position]` translate as texel fetches.
