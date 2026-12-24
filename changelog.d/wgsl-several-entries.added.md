WGSL input reads modules with several entry points of one stage. A workgroup size named by an override keeps the
override's default (the size had been 1 unless the pipeline set it), and one override may size several dimensions. WGSL
output reads a built-in by the name of the entry parameter that already carries it.
