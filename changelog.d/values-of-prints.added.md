A program may read what `printf` returns. OpenCL C's gives 0 and CUDA's the number of its arguments, on every target that prints: `int r = printf("%d", x);` becomes `int r = (printf("%d", x), 0);`.
