Metal kernels and helpers now use one pointer type when a template names a scalar through both a typedef and its underlying type. This fixes MLX scatter updates for half and bfloat16.
