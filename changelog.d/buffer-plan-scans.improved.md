Large shaders with storage buffers translate faster by sharing layout work across helpers and avoiding a redundant program copy when WebGL rewrites pointer accesses as texture reads.
