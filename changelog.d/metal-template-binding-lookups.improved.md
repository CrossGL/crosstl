Metal template specialization now looks up only the local constants and declared types that each argument references, reducing work in kernels with many local declarations.
