HLSL texture methods accept a texel offset given as one number, as in `t.SampleLevel(s, uv, 0, 0, status)`, and
`Texture2DMS.Load` accepts an offset for every target. A sampler declared with a `t` register, whose class DXC
ignores, translates to GLSL.
