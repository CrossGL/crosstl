HLSL and Slang coverage now checks memory fences before a shader stores its result. A translation that drops a required fence could previously pass by writing the same zero.
