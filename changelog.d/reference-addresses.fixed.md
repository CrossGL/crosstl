CUDA and HIP keep a caller's address when a helper returns `&s` for its `const T& s` parameter. Reading through the returned pointer now sees later changes to the object.
