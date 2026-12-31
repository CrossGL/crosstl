GLSL generation now checks which fields a helper writes once per overload
during each range analysis, even when a loop calls the helper repeatedly.
