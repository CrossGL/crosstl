GLSL, CUDA, HIP and OpenCL input keep the parentheses of an assignment whose member or element is read:
`(v = w).x` was imported as `v = w.x`, which stores another value in `v`. OpenCL selections such as `(v = w).s2` and
`(v = w).lo` are now written with letters too (#6339, #6429).
