Metal evaluates a GLSL buffer subscript once when a write touches several components or updates one in place. It diagnoses assignments used as values when the store needs several statements.
