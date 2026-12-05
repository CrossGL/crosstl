Slang output writes a matrix times a vector `select(...)`, such as
`m * select(a, b, c)`, as `mul(...)`. It used to write `*`, which slangc
rejects for a matrix and a vector (#5287).
