- A write to a kernel's local array is no longer refused in HLSL, SPIR-V and Slang output when another kernel of the file
  has a read-only buffer of the same name that is read through a pointer to another type.
