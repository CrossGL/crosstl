Vertex and pixel entry points whose HLSL or Slang interface structure nests
another structure translate, and link by the semantics of the nested fields.
They were refused as a missing stage output, and GLSL and WGSL output of the
ones that passed did not compile. A structure that is both a vertex input and
a stage varying, such as a pass-through `V main(V input)` with `SV_Position`,
now gets a separate copy for each role: GLSL output did not declare the pixel
stage's input, and Metal output read it as a vertex attribute.
