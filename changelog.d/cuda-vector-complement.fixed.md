CUDA output writes `~` on integer vectors and `-` on unsigned vectors as componentwise helpers; CUDA's vector types have neither operator, so the output did not compile.
