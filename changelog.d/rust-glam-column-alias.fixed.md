Rust input keeps a saved glam `col_mut` reference attached to its original matrix column even when the index changes. Reassigning a mutable reference now reports an unsupported operation.
