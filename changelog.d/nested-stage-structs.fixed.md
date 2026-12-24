HLSL and Slang vertex and fragment shaders whose input or output structure contains another structure
(`struct VsOut { Attr a; float4 pos : SV_Position; }`) now translate to every graphics target. The semantics of the
inner structure were not found, and WGSL and Metal output declared a structure as one interface member.
