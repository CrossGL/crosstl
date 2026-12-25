HLSL stage structures whose semantics overlap, such as `float3 c[2] : TEXCOORD2` before a member at `TEXCOORD3`,
translate. Shaders written for Vulkan have them, where the stages link by location: the members keep their
`[[vk::location]]`, or are counted in order as DXC does.
