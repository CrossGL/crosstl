Pointer lowering now groups references and calls once per function. Large Metal kernels with hundreds of local pointers no longer need a separate scan of the full function for each pointer (#5419).
