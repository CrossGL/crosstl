- Metal output of GLSL's `interpolateAtSample`, `interpolateAtCentroid` and `interpolateAtOffset` and of HLSL's
  `EvaluateAttribute...` functions: the input becomes an `interpolant<T, P>` member of the stage input, and the call its
  method. Such programs were refused.
