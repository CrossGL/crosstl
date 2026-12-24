A vertex output parameter with `gl_Layer` or `gl_ViewportIndex`, as in `out int slice @gl_Layer`, now gives GLSL that compiles. The output declared `flat out int gl_Layer;`, which GLSL does not allow.
A vertex output parameter with a built-in that GLSL lacks, such as `gl_PrimitiveShadingRateEXT`, is now refused, as a structure member already was. It became an ordinary output.
