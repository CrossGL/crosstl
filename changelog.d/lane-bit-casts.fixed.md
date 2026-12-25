Bit casts between vectors of different lane widths, such as Metal's `as_type<uchar4>(word)`, WGSL's
`bitcast<vec2<f16>>(word)` and Slang's `bit_cast<half2>(word)`, now translate to every target; most targets refused them,
and Mojo and Slang output kept casts that do not compile. A cast between types of different sizes is refused.
