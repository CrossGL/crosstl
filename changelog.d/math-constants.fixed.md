Metal output writes `M_PI` and the other constants of C's `<math.h>` as `float` literals. `x * M_PI` gave an undeclared name there, and `sin(x * M_PI)` was refused.
