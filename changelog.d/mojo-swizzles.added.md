The Mojo importer reads `v.shuffle[3, 2, 1, 0]()` and `v.slice[2, offset=1]()` as the CrossGL swizzles `v.wzyx` and
`v.yz`, and `Array[T, N](fill=value)` as an array of `N` copies of `value`. A shuffle of two vectors, a lane out of
range and a fill value that is the result of a call are refused by name.
