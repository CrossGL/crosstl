- SPIR-V, WGSL and Slang output accept local arrays sized by narrow integer constants of the function, such as Metal's
  `constexpr short N = W / 2; float a[N];`. SPIR-V refused them, and the other two were invalid.
