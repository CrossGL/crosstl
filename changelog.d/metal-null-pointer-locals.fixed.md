Metal output sets a pointer to `nullptr` instead of to `&nullptr`, which Apple's compiler rejects, and Metal input reads `NULL` as `nullptr`.
