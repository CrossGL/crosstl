Metal output now requests safe arithmetic within functions that explicitly narrow floats to half precision and then widen them, preserving binary16 rounding under fast math.
