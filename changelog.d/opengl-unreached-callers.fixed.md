- GLSL output leaves out functions that no stage reaches when they call a member function that is left out too. The
  call had no declaration, so glslang refused the shader. Other overloads of the caller keep their own bodies.
