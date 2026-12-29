GLSL translation now reuses the list of possible writes in nested loops when checking array bounds. Each loop still checks which declaration a write reaches.
