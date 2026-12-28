Run runtime-array length comparisons with both storage buffers live. Each shader now stores the input buffer's length in the output, so a discarded input can no longer prevent a device comparison.
