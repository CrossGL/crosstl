HLSL and Slang output of a shader that reads the base vertex or base instance
adds the base to vertex and instance indices that include it (`gl_VertexID`,
`gl_VertexIndex`, `gl_InstanceIndex`, MSL `[[vertex_id]]`, `[[instance_id]]`).
`gl_VertexIndex - gl_BaseVertex` used to subtract the base from Direct3D's
`SV_VertexID`, which excludes it already.
