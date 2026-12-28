Metal static member lookups now select the same explicit struct specialization for equivalent integer spellings such as `int` and `int32_t`. This fixes invalid initializers in MLX slice updates.
