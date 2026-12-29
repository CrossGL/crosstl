GLSL generation spends less time checking integer array indices in large shader
functions. It visits nested reads and writes directly and skips the search for
shadowed names when all declarations have distinct names.
