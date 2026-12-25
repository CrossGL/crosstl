HLSL resources with a template spelling for their element, such as
`RWStructuredBuffer<vector<uint64_t, 4> >`, `RWBuffer<vector<float, 4> >` and
`RWTexture2D<vector<uint, 4> >`, translate like the ones with a plain name.
They were refused, lost their integer type or gave HLSL that does not compile.
