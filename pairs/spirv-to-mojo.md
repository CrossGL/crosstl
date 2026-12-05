# CrossTL translation matrix: SPIR-V to Mojo

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature Mojo has too straight to Mojo, and mojo checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 73.4 %: 177 supported, 18 refused, 46 wrong, 2 untested.

## Gaps

<details>
<summary>64 gaps: 18 refused, 46 wrong</summary>

Wrong, by cause:

- `all members of 'TrivialRegisterPassable' struct must themselves be 'TrivialRegisterPassable'` (45): `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan2`, `Atanh`, `Ceil`, `Cos`, `Cosh`, `Exp`, `Exp2`, `FAbs`, `FClamp`, `FMax`, `FMin`, `Floor`, `Fma`, `FrexpStruct`, `InverseSqrt`, `Ldexp`, `Log`, `Log2`, `ModfStruct`, `OpBitCount`, `OpBitReverse`, `OpGroupNonUniformFAdd`, `OpGroupNonUniformFMax`, `OpGroupNonUniformFMin`, `OpGroupNonUniformShuffle`, `OpGroupNonUniformShuffleDown`, `OpGroupNonUniformShuffleUp`, `OpGroupNonUniformShuffleXor`, `Pow`, `Round`, `Sin`, `Sinh`, `Sqrt`, `Tan`, `Tanh`, `Trunc`, `nested-struct-buffer`, `struct-array-buffer`, `struct-buffer`, `struct-buffer-copy`, `struct-buffer-packing`
- `cannot read from discard pattern '_'`: `buffer-in-helper`

Refused, by diagnostic:

- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (<feature>: uint) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become ker` (4): `local-invocation-index`, `local-invocation-index-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (<feature>: uint) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel loca` (4): `num-subgroups`, `num-subgroups-in-helper`, `subgroup-size`, `subgroup-size-in-helper`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (tile: float[N]) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel locals, and` (3): `barrier-in-loop`, `shared-memory`, `shared-memory-in-helper`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (<feature>: uint) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel locals` (2): `subgroup-id`, `subgroup-id-in-helper`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (<feature>: uint3) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel lo` (2): `num-workgroups`, `num-workgroups-in-helper`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (tile: Pair[N]) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel locals, and`: `shared-struct-array`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (tile: float4[N]) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel locals, an`: `shared-vector-array`
- `project.translate.mojo-refused: MojoRefusal: Mojo has no global variables, so a variable declared outside a function (tile: float[N][N]) has no Mojo spelling; only uniform values, storage buffers of a runtime-sized array and HLSL structured and byte-address buffers, which become kernel arguments, private variables, which become kernel locals,`: `shared-2d-array`

</details>

<details>
<summary>2 untested: type 2</summary>

- `slangc or spirv-dis is not installed` (2): `pointer-arithmetic`, `pointer-local`

</details>
