GLSL ES output writes 64-bit integers as pairs of 32-bit words, as WebGL and WGSL output do. It refused every program that had one. Buffers and constant blocks keep the layout the host writes.
