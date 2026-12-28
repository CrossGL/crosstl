CUDA and HIP output no longer hide a variable or function called `cgl_out_N` or `cgl_value` behind the locals of a call
that copies its `out` and `inout` arguments. The call read the local instead (#6344).
