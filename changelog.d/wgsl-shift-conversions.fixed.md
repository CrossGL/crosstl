WGSL output now converts the result of a shift (`<<`, `>>`) when it is stored
in a float scalar or vector, as it already did for `&`, `|` and `^`. It used to
leave the integer shift unconverted, which naga rejects (#3720).
