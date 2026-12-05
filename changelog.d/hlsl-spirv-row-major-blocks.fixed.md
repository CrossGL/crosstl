HLSL and Slang output now store the row-major matrix members of an imported SPIR-V
storage block transposed, so `m[0][1]` of a `RowMajor` `mat2` lands at byte 8 (row
1, column 0) as the block's `MatrixStride` says. The pass that transposes row-major
buffer members ran before the SPIR-V importer's `RWStructuredBuffer<Block>`
declarations became buffer blocks, so it skipped them and wrote every such matrix
column by column.
