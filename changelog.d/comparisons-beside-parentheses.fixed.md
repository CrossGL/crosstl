`a < b && c > (d)` in GLSL, HLSL and Slang was read as a call of a template `a`. It is a pair of comparisons again, so the names in it are resolved and `a < b ? c > (d) : e` parses.
