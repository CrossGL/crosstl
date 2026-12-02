GLSL ES output (`gles`) follows the ESSL rules desktop GLSL does not have: it writes the explicit conversions GLSL ES
needs (literals, subgroup lane operands, buffer lengths and bit counts stored to a `uint`), declares a storage image
`readonly` or `writeonly` from its use, renames a program name that hides a built-in function, enables
GL_NV_shader_noperspective_interpolation for `noperspective` and refuses the stages and built-ins GLSL ES lacks
(#5055, #5056, #5057, #5058).
