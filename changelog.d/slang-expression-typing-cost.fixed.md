Slang output types each operand of a binary or unary expression once. A
left-deep chain such as `a[0] + a[1] + ...` used to take time exponential in
its length (an 18-term CUDA sum took 19 seconds and a 120-term one did not
finish); typing is now quadratic, and an 18-term sum translates in a fraction
of a second.
