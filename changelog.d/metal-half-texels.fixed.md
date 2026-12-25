Values that a Metal shader reads from a half texture are half values in
arithmetic, as Metal defines them. HLSL output refused such programs, and other
targets computed with values that were never rounded to half.
