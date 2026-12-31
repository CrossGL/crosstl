OpenGL output takes an image atomic inside a larger expression, such as `(imageAtomicAdd(img, p, 1u) - 3) / 2`. It was refused because its type was not known.
