CUDA and HIP input calls the constructors, operators and default member values that a structure defines, and writes through the references its member functions return. A constructor with a body, a default member value and an `operator==` were ignored before in CUDA, which gave wrong values.
A brace list that leaves out members, `P{.b = 1.0f}`, gives them their default values, or zero.
