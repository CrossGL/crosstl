Metal template deduction now shares a snapshot of known function return types across call sites, avoiding repeated sorting and storage of the full table for each generated kernel.
