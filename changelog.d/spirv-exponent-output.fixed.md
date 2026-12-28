SPIR-V output keeps user variables and structures whose names resemble the results of `frexp` and `modf`. Assigning their second results no longer needs a temporary store and reload.
