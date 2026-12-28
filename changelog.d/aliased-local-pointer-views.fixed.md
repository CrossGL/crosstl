Helpers receiving several byte views into one local array now share the caller's packed storage and keep each pointer's byte offset, so writes through one view are visible through the others.
