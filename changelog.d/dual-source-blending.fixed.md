The two fragment outputs of dual-source blending translate to HLSL as SV_Target0 and SV_Target1 instead of being refused, keep their index in Metal output, and are imported from HLSL's vk::index.
