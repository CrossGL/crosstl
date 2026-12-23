"""Turns every measured gap in CrossTL into a tracked, labelled GitHub issue.

``python -m tools.tracker`` reads what the scheduled workflows measured (the published coverage report, the corpus and
fuzz artifacts, the conformance scoreboards and the runs themselves) and keeps one issue open for each distinct cause.
Each issue sits under an epic and in a milestone of ``.github/roadmap.yml``. The coverage workflow files the tracking
issues of each language and the bugs of its wrong results (:mod:`tools.coverage.issues`); this package files the rest
and places both. Nothing is written without ``--apply``.
"""
