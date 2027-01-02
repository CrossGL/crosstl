Metal lambdas can now capture local variables declared with globally qualified types such as `::data::Box`. The importer previously stopped with an attribute error when reading those declarations.
