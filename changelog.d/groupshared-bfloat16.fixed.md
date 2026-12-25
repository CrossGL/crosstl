HLSL output keeps a program-scope or aggregate-referenced threadgroup array of
`bfloat` in 16 bits per element (`groupshared uint16_t`). Each element used to
take a 32-bit word, so arrays above 16 KiB exceeded Direct3D's 32 KiB limit.
