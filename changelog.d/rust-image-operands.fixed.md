Rust output uses 32-bit float levels and gradients when sampling a 1D texture array. This fixes a rust-gpu validation error for literal levels such as zero. Texel fetches keep their integer levels.
