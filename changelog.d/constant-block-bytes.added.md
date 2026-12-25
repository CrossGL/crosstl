SPIR-V, WGSL and Slang output accept `bool`, `short`, `uchar` and `half` members in a Metal `constant` struct, which
they refused. The block is declared as the 32-bit words of the same bytes, and each member is read from its own.
