Rust output: byte-address buffers are rust-gpu `&[u32]` word slices (`GetDimensions` reads four times the slice
length), `int64_t` and `uint64_t` are `i64` and `u64`, a GLSL array constructor `T[N](...)` is a Rust array, `printf`
is `spirv_std::debug_printf!` with each value checked against its conversion, and a negative literal cast to an
unsigned type is typed first (`(-3i32) as u32`).
