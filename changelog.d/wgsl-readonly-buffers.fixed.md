WGSL output declares a `@readonly` buffer `var<storage, read>`, and every texture sample that a compute stage reaches, `textureOffset` included, names level 0.
