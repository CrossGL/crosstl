Slang output of CrossGL keeps a pointer that is declared directly in a constant block, so the members after it stay in place. The pointer was left out and slangc rejected the shader.
