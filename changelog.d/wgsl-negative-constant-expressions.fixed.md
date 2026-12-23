WGSL output converts a negative constant expression to `u32` through `i32`, so `uint u = 1 - 2;` is `u32(i32((1 - 2)))`.
This also covers `~0`, `i & ~3` and `true ? -1 : 2`. It used to write `u32((1 - 2))`, which naga rejected because `u32`
cannot represent -1 (#3712).
