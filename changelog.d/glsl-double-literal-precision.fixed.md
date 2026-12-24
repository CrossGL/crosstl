GLSL input keeps `0.1lf` a `double` in arithmetic of literals, such as `float(0.1lf * 3.3lf)`, which other targets computed in single precision.
