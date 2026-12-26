GLSL ES output of a conditional between two 8- or 16-bit integers of one type now compiles: `c ? uchar(a) : uchar(b)` was written as an `int` where a `uint` was needed.
