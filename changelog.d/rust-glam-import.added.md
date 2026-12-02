Rust input imports glam's matrix and vector API: `MatN::from_cols`, `from_matN`, `from_cols_array`, `from_diagonal`,
the `x_axis`..`w_axis` columns, `col`/`row`, `mul_vecN`/`mul_matN`/`add_matN`/`sub_matN`, `mul_scalar`/`div_scalar`,
`mul_transpose_vecN`, `transpose`/`determinant`/`inverse`, `transform_point3`/`transform_vector3` and their 2-D
forms, `cmpeq`..`cmpge`, `BVecN::all`/`any`/`test`/`bitmask`, the `as_*` conversions and the `wrapping_*` integer
operators, plus num_traits' float constants, `log(base)`, `copysign`, `is_sign_negative`/`is_sign_positive` and
the inverse hyperbolic functions. Operands that a lowering repeats must be free of side effects, else the import is
refused.
