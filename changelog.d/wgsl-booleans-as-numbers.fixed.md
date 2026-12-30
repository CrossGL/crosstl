WGSL output converts the result of `isnan`, `isinf`, `isfinite`, `signbit`, `any` and `all` where a Metal shader keeps it in a number. The output did not compile.
