CrossGL refuses a vector whose element type is no scalar, such as `vec2<vec2<float>>` or `vec2<S>` for a structure
`S`, and one whose constructor names an undeclared element type, `vec2<foo>(x)`. Both used to give output that the
target's compiler rejects, or a `float` vector in SPIR-V output (#3749, #3750).
