Pointer lowering now tracks which functions have already been specialized. This avoids a scan of the growing list of instances for every function in a large Metal library (#5419).
