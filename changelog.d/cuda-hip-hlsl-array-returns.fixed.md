CUDA and HIP output return a fixed-size array from a function in a generated
`CrossGLFixedArray` wrapper struct holding the array, where they used to write
`__device__ float[2] same(float x[2])`, which nvcc and hipcc reject because C++
cannot return a built-in array. A local initialized from such a call is held
as the wrapper, an assignment of a result to a plain array copies element by
element through a temporary, and a wrapper value passed to an array parameter
is passed as its `value` member. HLSL output now also declares a local taking
the result of a generic function specialized over an array type with the
lowered vector or struct type the specialization returns, instead of the array
type DXC rejects the initializer for (#3728).
