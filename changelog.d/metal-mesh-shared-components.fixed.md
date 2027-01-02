Metal mesh shaders that collect matrix components from multiple threads now store them as separate scalars before assembling the columns, so one row cannot overwrite another.
