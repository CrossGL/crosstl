WGSL uses private storage for small, fixed workgroup arrays when a single compute invocation owns every access. Shared, atomic and address-sensitive operations retain workgroup storage.
