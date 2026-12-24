WGSL output accepts `match` and enumerations whose variants carry data, which it refused. An enumeration such as
`enum Shape { Circle(float), Empty }` becomes a structure of the variant's number and its data, also inside a generic
structure such as `Result<T, E>`, and a `match` becomes `if` and `else`.
CrossGL's built-in `Option<T>` can be matched, and `T::zero()`, `T::one()`, `a.add(b)` and `a.mul(b)` on a type
parameter are written as operators, so `examples/advanced/GenericPatternMatching.cgl` translates to WGSL.
