Mojo atomics whose old values are never read are written without memory barriers, which WGSL refuses in branches and loops that depend on the thread.
