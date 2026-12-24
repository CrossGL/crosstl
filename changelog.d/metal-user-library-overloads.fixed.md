Fixed wrong results from Metal input: a function of the source named like a Metal library function, such as `max(bool, bool)`, no longer takes over calls that the library function matches better.
