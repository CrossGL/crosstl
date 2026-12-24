WGSL and SPIR-V output accept a module variable that starts from another
variable or from a call, as in `float scale = base * 3.0;`. Each entry point
that uses the variable assigns it first. Both targets wrote the expression at
module scope, where neither allows it.
