The CUDA importer reads `f(*p);` as a call. It was taken for the declaration of a pointer `p`, so the program was refused, and `f<int>(*p);` lost the call without a warning.
