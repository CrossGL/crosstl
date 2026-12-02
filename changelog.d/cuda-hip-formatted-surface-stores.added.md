CUDA and HIP output store to storage images whose bound view decides the texel format (HLSL
`RWTexture2D<unorm float4>`, CrossGL `@texel(unorm, vec4)`): CUDA through PTX `sust.p` formatted stores, HIP
through the image descriptor's format, which also gives HIP formatted loads. CUDA loads of such images, and CUDA
layered and cube images, are refused with a diagnostic.
