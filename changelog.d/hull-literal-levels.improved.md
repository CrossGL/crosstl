HLSL and Slang output now returns constant tessellation factors directly when the control points are independent, avoiding a second run of the shader for every point in a patch.
