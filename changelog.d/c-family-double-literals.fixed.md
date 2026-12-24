CUDA, HIP and OpenCL C output write an unsuffixed floating literal as a `double` constant where a `double` is required, instead of as the nearest `float`: `double d = 0.1;` no longer becomes `0.1f`.
