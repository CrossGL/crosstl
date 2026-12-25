Rust output takes derivatives in functions that only fragment stages call, and Rust input knows the result types of `ddx`, `ddy` and `fwidth` from `spirv_std::arch`.
