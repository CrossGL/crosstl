CUDA and HIP output evaluate the argument of a scalar `sign()` once. A call or
an increment inside it, as in `sign(next(x))` or `sign(i++)`, used to run twice
when the value was not positive.
