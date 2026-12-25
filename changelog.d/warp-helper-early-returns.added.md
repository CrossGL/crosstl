CUDA device functions with warp intrinsics may return early: `if (row >= rows) return;` before a warp reduction is translated instead of refused.
