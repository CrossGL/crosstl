The bits of a half read straight from a buffer (`as_type<ushort>(a[i])`) were those of a float in SPIR-V output, and invalid in WGSL output.
