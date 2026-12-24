CrossGL reads a braced constructor of one value, `S{x}` and `Box<int>{3}`. `S{x, y}` gives the members their values in
order when `x` or `y` names no member of `S`, where it used to be refused as an unknown field.
