Kernels such as Candle's stream-K fixup keep their early returns when a whole workgroup exits before
a barrier on another path. This avoids unnecessary masks and restores strided writes on lavapipe.
