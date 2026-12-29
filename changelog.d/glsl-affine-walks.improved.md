GLSL translation spends less time checking array indices in compute kernels
by collecting reads and possible writes together when tracking related
integer values (#5922).
