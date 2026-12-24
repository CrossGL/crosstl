Slang output keeps the binding numbers of a Metal entry point's resources.
slangc numbers entry-point parameters in declaration order, so a kernel that
listed `device float* out [[buffer(1)]]` first read its output buffer as its
input. These resources are now declared at module scope with their numbers.
