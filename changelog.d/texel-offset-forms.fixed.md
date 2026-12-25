A scalar texel offset in HLSL (`t.SampleLevel(s, uv, 0.0, 0)`) becomes a vector, and an offset on `Texture2DMS.Load` moves the position that is read. Both were refused by most targets.
