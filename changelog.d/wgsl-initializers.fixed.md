WGSL output of array and constant initializers: elements and shader-scope
constants are converted to the declared type, short lists are filled with zeros
for nested arrays and sizes named by a constant, a `half` vector takes a brace
list, a constant local can size an array, and a negative constant expression
converts to `uint`. Slang output also lets a constant local size an array.
An integer bias of `textureOffset` and level of `textureLod` are converted.
Reading an element of a split stage array evaluates its index once, and a `for`
update may assign a split stage matrix.
