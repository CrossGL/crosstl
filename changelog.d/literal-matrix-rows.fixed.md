HLSL and Slang now emit matrix literals in row order without a runtime
transpose. This fixes unoptimized Slang matrix products that failed to run
on lavapipe. Constructors containing calls keep their argument order.
