WGSL output accepts `match` and enumerations whose variants carry data, which it refused. An enumeration such as
`enum Shape { Circle(float), Empty }` becomes a structure of the variant's number and its data, also inside a generic
structure such as `Result<T, E>`, and a `match` becomes `if` and `else`. SPIR-V and Slang output take the same path:
they accept CrossGL's built-in `Option<T>` in a `match` and `Result::Ok(x)` in a generic function, and compare with a
variant (`s == Shape::Empty`), which was invalid code. `T::zero()`, `T::one()`, `a.add(b)` and `a.mul(b)` on a type
parameter are written as operators. `examples/advanced/GenericPatternMatching.cgl` translates to all three.
