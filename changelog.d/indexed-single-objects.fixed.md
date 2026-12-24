- SPIR-V, Slang and WGSL output translate Metal helpers that read and write `x[i]` where the call passes the address of
  one local value, as in `tsum(&mean, buffer, lid)`. They were refused.
