Rust helper functions that take a slice, `&[T]` or `&mut [T]`, translate to every target: each buffer or array passed gets its own copy of the function, and `len()` gives the length of the buffer.
