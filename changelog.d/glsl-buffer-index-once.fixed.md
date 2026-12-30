A compound assignment to a GLSL storage buffer element, such as `e.p[i++] += v`, evaluates the index once. Every target
ran it twice. An assignment used as the value, as in `e.p[0] += (i = 4)`, keeps its parentheses (#6558).
