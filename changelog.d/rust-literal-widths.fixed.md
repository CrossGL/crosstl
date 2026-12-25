Unsuffixed Rust integer literals take the 64-bit type of their context, and `i64` and `u64` suffixes are kept. `let mask: u64 = 1 << 40` used to become a 32-bit shift with an undefined result.
