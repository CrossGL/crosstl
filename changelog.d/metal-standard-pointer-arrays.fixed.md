- Metal's `array<device T*, N>` can be a local variable or a parameter: it could not be read before. As a buffer argument
  of a kernel, which Metal rejects, it gets an error that says so.
- Metal output of a function that changes its by-value copy of an array of pointers no longer changes the caller's array.
