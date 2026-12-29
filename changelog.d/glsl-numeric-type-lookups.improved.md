GLSL generation reuses immutable arithmetic metadata and maps each numeric operand’s type once per query, while still resolving aliases and generic substitutions in the current program (#5922).
