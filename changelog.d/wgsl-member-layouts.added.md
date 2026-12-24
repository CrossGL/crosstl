WGSL input keeps the `@align` and `@size` of structure members in every target, and a uniform buffer whose WGSL layout is not std140, such as one with a `mat2x2<f32>`, is read at the right offsets.
