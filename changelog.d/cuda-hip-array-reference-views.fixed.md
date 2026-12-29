CUDA and HIP device functions now preserve writes through explicit and inferred
pointers to array members of reference parameters. Such writes used to update a
temporary copy and leave the caller's data unchanged.
