GLSL and GLSL ES output translate a texture operation whose resource operand is marked `nonuniformEXT`, as a SPIR-V
`NonUniform` sampler load imports (`textureLod(nonuniformEXT(tex[nonuniformEXT(k)]), ...)`), instead of refusing it:
GL_EXT_nonuniform_qualifier accepts the marker on any expression, and the operand names the resource it marks.
