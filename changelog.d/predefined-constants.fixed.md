`INT_MAX`, `UINT_MAX`, `UCHAR_MAX` and the other integer limits of C and Metal translate to every target, which
refused them. WGSL and Slang output write `INFINITY`, `NAN`, `FLT_MAX` and `M_PI_F` as their values; they copied the
names, which their compilers do not know. Slang output accepts a structure member named like a type parameter.
