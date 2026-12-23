Rust output checks a storage buffer marked `@buffer_layout(metal)` or `@buffer_layout(hlsl_structured)` against that
layout instead of std430. A Metal `{ float3 a; float b; }` or an HLSL `{ float3 a; float4 b; }` buffer is now refused
instead of read at other bytes than the host wrote, and an HLSL `{ float a; float3 b; }` buffer, which rust-gpu places as
HLSL does, is bound instead of refused.
