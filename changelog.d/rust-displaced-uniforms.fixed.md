Rust output reads a uniform structure whose std140 layout differs from Rust's, such as one with a `vec3` after a `float` or a `mat3`, instead of refusing it.
