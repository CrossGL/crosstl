GLSL generation stops checking later helper arguments once an unknown value
rules out proving a return bound or field update. Generated calls still
evaluate all arguments.
