Helper functions that read the fields of a fragment shader's input block, or of an input structure with nested
structures, translate to Metal, SPIR-V and GLSL again. The output named a variable that only the entry point declares.
A helper can forward the copy even when a parameter, a local variable or a loop binding hides its name.
