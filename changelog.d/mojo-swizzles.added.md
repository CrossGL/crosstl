The Mojo importer reads `v.shuffle[3, 2, 1, 0]()` as the CrossGL swizzle `v.wzyx`. A shuffle of two vectors, a lane
outside the vector and more than four lanes are refused by name.
