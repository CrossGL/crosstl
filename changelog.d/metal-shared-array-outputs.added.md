Metal output now handles CUDA helpers that return addresses of fixed shared
arrays through pointer arguments. Calls in a threadgroup share the same arrays,
and assigning two outputs to the same pointer keeps the last assignment.
