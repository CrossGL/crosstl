WGSL input reads storage buffers that hold a structure, a sized array, a scalar, a vector or an atomic. Only
runtime-sized arrays were accepted, so a buffer such as `struct Particles { particles: array<Particle> }` was refused.
