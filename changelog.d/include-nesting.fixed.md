Metal, HLSL, Slang, CUDA, HIP, OpenCL and GLSL input refuse headers that include each other without end, and name the
file and line. The limit is 200 levels with the main file, and they used to end in a `RecursionError` (#6346).
