`length()` of a GLSL block that holds only a runtime array is an `int` in every target. It was unsigned, so `data.length() - 5` of a shorter array became a large number.
