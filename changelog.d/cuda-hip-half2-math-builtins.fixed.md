CUDA and HIP output computes `abs`, `sign`, `fract`, `min`, `max`, `clamp`,
`step`, `atan(y, x)`, `smoothstep` and `mix` with a scalar weight on a native
`half2` (`f16vec2`, `vec2<f16>`) lane by lane in `float`, through generated
helpers that read the lanes with `__low2float` and `__high2float`, and writes
`fma` of three `half2` values as `__hfma2`. CrossTL used to pass the whole vector
to the `float` functions, which nvcc rejects, and to compare it in one `?:`, which
HIP evaluates as a single `bool` for both lanes (#5297).
