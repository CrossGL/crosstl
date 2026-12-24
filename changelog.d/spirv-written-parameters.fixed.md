SPIR-V output keeps a by-value parameter that the function writes in one variable from the start of the function. A
loop that counted its parameter down never ended, because its condition kept reading the original argument, and a
write inside one branch was lost after the branch (#2282).
