The Metal importer indexes materialized struct names once per template scan, reducing repeated work for kernels with many uses of the same specializations.
