Metal output keeps a cast of an array to an aligned byte record when the array decays to a pointer, as in
`(threadgroup Bytes*)(tile + 2)`. It was refused with `source-alignment-unproven`, while `&tile[2]` was accepted
(#2171).
