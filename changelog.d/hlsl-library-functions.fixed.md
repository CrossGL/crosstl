HLSL ray tracing output now compiles as a library that exports its functions: functions that take a texture, sampler or buffer are declared `static`, since DXC refuses to export them.
