- Metal's varyings link by name or `[[user(KEY)]]` in every target. A fragment function whose `[[stage_in]]` structure
  orders its members differently from the vertex or mesh output, leaves some out, or nests the mesh structures in another
  order read other members' values, since the targets link by location. Keys such as `user(locn2_1)`, which SPIRV-Cross
  and naga write, keep that location and component. Structures written in CrossGL link by name as well, as they did in
  GLSL output only.
- Slang output keeps the locations of an entry point's second input or output structure, a mesh shader's primitives
  included. slangc added them to those of the first. `[[user(KEY)]]` becomes the semantic `KEY`, where every such member
  had the semantic `user`.
- SPIR-V output numbers a mesh shader's outputs in the order of their declaration, with all columns of a matrix and the
  locations and components that the source states. It numbered them in the order of the first writes.
