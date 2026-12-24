SPIR-V, WGSL and Slang output reads and writes a pointer cast to another element
type, such as `(device ushort*)words` or `(device half4x4*)(bytes + offset)`, at
the bytes it reaches in the source language, through helpers, locals and pointer
arithmetic. SPIR-V output read such a view in a helper as the buffer's own
elements without an error, and WGSL and Slang refused it. An entry point may
also move its own buffer parameters (`src += offset;`), read `*(buffer + n)`
without a pointer variable, and name another variable like a pointer (#4429).
