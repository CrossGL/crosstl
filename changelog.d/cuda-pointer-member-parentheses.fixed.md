CUDA and HIP output keeps the parentheses around the pointer of a `->` access, so `(++s)->v` no longer increments the member.
