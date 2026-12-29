CrossGL now rejects mismatched vector widths in arithmetic and compound assignments before a backend can silently drop components. Scalars still broadcast to vectors.
