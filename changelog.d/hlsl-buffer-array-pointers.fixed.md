HLSL output passes one element of a buffer array, such as `helper(rws[1])`, as
that buffer. It passed the whole array with the index as an element offset,
which DXC rejected.
