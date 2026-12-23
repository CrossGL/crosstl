Rust output reads the GLSL shader clocks (`clockARB`, `clock2x32ARB`, `clockRealtimeEXT`, `clockRealtime2x32EXT`)
with spirv-std's `read_clock_khr` and `read_clock_uvec2_khr`, and declares `gl_SampleMaskIn`, `gl_SampleMask` and
`SV_Coverage` as `#[spirv(sample_mask)]` entry parameters of type `[u32; N]`, instead of refusing them.
