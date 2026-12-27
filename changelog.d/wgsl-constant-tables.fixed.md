WGSL output no longer reserves a binding for a constant table that it writes as a `const`, so the table does not clash with a buffer of the same number.
