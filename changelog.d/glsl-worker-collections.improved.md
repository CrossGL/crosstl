Parallel GLSL generation on CPython avoids scanning the shared program during garbage collection in each worker. Per-entry copies remain collectible.
