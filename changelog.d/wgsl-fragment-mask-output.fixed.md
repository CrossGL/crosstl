WGSL fragment outputs now read the final word of a one-element sample mask array. This preserves Rust sample mask writes and signed inout masks on early returns.
