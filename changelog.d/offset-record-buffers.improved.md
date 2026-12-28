GLSL and HLSL translation skips an extra pass for CUDA and HIP modules where
every kernel reads records from an untyped buffer, including kernels that
apply a byte offset before the record cast (#5922).
