Whole CUDA warp matrix fragments with 32 lanes now distribute 16×16, 8×32 and 32×8 products across consecutive local invocations, storing only the rows and column each lane needs.
