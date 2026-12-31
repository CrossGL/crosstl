CrossTL now finds the variables an expression reads and writes in one pass and looks up only the functions it calls.
This speeds up evaluation order checks in shaders with many helpers or kernel specializations.
