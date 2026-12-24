Metal, HLSL, Slang, WGSL and Mojo output refuse a call to an undeclared
function whose name starts with `__`, such as CUDA's `__umulhi`, when they have
no equivalent for it. They used to copy the call, which no compiler accepts.
