- Metal shaders for SwiftUI and Core Image are read: `SwiftUI::Layer`, which samples at a place in its view instead of
  its texture, Core Image's `sampler`, `sample_t`, `destination` and colour functions, and functions in `extern "C"`.
- Metal output writes `[[stitchable]]` functions and `SwiftUI::Layer` parameters.
