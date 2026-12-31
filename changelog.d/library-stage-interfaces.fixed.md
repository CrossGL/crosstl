- A file with several vertex or fragment shaders, such as an HLSL file with a second vertex shader for shadows, is
  translated even when not every vertex shader writes what every fragment shader reads. It was refused with "Missing
  cross-stage interface output", for every target.
