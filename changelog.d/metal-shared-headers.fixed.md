Metal shaders translate when they pass a member of an argument buffer to a
template function, declare argument buffers they never use, take sizeof of an
array whose size comes from its initializer, or call length_squared and
distance_squared.
