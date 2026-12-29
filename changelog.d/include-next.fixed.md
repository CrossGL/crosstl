CUDA, HIP, OpenCL and Metal input follow `#include_next`, which the first three dropped without an error and Metal
refused. HLSL, Slang and GLSL have no such directive and refuse it with the file and line (#6348).
