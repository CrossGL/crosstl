Metal output keeps the signed result and vector width of `findMSB` and `findLSB` in larger expressions. This fixes nested scans and WGSL `countLeadingZeros` on integer vectors.
