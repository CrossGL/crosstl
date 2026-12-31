- Metal library calls that mix a number with vectors, such as `fma(s, v, v)`, `atan2(v, 1.0)` and `mulhi(v, 3)`, make a
  vector of the number in every target. Most of these calls were refused or gave code that its compiler rejects.
