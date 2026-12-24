SPIR-V output now sizes arrays and module-scope constants by a specialized
`gl_WorkGroupSize` (`layout(local_size_x_id = 3)`): a component becomes an
`OpSpecConstantOp CompositeExtract` of the `WorkgroupSize` composite, arithmetic
on it becomes further `OpSpecConstantOp` instructions, and an array sized by
such a value is an `OpTypeArray` with that length, as glslang writes it. It
used to refuse both the array extent and the constant. MSL and HLSL keep
refusing, since their array bounds must be compile-time constants (#4238).
