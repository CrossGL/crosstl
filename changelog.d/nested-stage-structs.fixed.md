HLSL and Slang vertex and fragment shaders whose input or output structure contains another structure
(`struct VsOut { Attr a; float4 pos : SV_Position; }`) now translate to every graphics target; the semantics of the
inner structure were not found. GLSL shaders with a named interface block now give valid WGSL, which cannot hold a
structure at one location.
