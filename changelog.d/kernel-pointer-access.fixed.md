CUDA kernels in a single file can now use the same buffer name for read-only
and writable pointer views in Metal. The last kernel's access mode used to
override the others, even for unrelated arguments.
