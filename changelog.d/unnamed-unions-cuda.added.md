Unions without a name in CUDA structures, such as the scales of llama.cpp's quantized blocks, are read as unions, also in member functions and with structures inside them. They were refused.
