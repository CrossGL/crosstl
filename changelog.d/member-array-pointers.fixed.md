HLSL and SPIR-V output follow a pointer that moves through an array member of a local structure. SPIR-V compared and subtracted such pointers wrongly, and HLSL output was invalid.
