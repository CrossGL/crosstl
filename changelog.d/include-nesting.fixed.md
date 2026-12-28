Metal, HLSL, Slang, CUDA, HIP, OpenCL and GLSL input refuse headers that include each other without end, and name the
file and line where 200 levels are exceeded. They used to end in a `RecursionError` (#6346).
