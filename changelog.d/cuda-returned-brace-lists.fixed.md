CUDA and HIP functions that return a brace list, such as `return {x, 2};`, now return its values. Before, every target silently returned zero.
