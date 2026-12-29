Metal, HLSL, Slang, CUDA, HIP and OpenCL input refuse a quoted `#include` whose
header cannot be found and name the header, the file and the line. They used to
drop the directive and report success. `#include CONFIG_HEADER`, where a macro
names the header, now reads that header, which was dropped as well (#4340).
