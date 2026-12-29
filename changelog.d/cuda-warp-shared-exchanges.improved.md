CUDA warp shuffles of one variable in a row now share one exchange through workgroup memory, which saves two barriers for
each shuffle after the first. Loops with an inner `break`, `continue` or `switch` and conditions read from read-only
buffers no longer count as non-uniform.
