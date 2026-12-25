GLSL output leaves out Metal argument buffer structures with pointer members that nothing uses, which no GLSL compiler accepts, and refuses a program that still uses one.
