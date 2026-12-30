HLSL translation reuses the GLSL limits found during analysis. HLSL and Slang skip tracing image arguments when no storage image parameter can receive a global image.
The HLSL generator skips sampler role inference for programs without any sampling, gather or texture LOD query calls.
