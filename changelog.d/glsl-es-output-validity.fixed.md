GLSL ES output (`gles`) follows more of the ESSL rules desktop GLSL does not have: it converts the subgroup lane
operands, buffer lengths and bit counts that meet a `uint`, renames a program name that hides a built-in function,
enables GL_NV_shader_noperspective_interpolation for `noperspective`, rounds `half` values from GLSL ES 3.10, declares
no `double` subgroup helpers, and refuses the stages, image types and built-ins GLSL ES lacks (#5054, #5164).
