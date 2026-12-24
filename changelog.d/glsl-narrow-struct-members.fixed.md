GLSL output keeps the byte offsets of storage-buffer structs with 8- and 16-bit members (`uchar`, `short`, `half`)
from Metal, HLSL, CUDA, HIP and OpenCL C. It used to widen each member to 32 bits, so the kernel read and wrote other
bytes than the host without a diagnostic.
