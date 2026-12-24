WGSL, CUDA, HIP and Mojo output reads the matrices of a structure that a GLSL block declares `row_major` by rows. The
order was dropped, so each such matrix was read and written transposed. CUDA, HIP and Mojo output also reads a
`row_major` matrix member of a constant block by rows.
