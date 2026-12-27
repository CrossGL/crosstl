HLSL fragment shaders retain signed arithmetic on stencil output parameters and convert the final result to the unsigned `SV_StencilRef` required by DXIL.
