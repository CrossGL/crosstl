CrossGL casts and generic calls may name a type alias as a vector's element type, `(vec2<real>)x` and
`pick<vec2<real>>(x)`, or as a type argument, `pick<real>(x)`. They used to be refused, or written with the alias's
name on targets that do not declare it. `vec2<f16>` and other sized element types work there too, and `vec3<int>(x)`
no longer reaches CUDA, HIP and Slang output as written (#3815, #3816).
