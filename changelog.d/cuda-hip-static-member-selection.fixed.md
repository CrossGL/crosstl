CUDA and HIP kernels can read static constants through objects of different
template specializations that declare the same member names. The importer
used to leave references to fields that the generated structures did not contain.
