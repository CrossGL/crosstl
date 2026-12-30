Warp shuffles and synchronization no longer use workgroup barriers when a
helper can change a loop bound or its buffer index differently in each warp.
