GLSL compute entry selection retains globals read or written before a same-named local declaration or outside its scope, including reads in its initializer.
GLSL and GLSL ES emit such stores to writable globals and keep read-only globals uniform when only the local is assigned.
