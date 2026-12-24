"""Comments that ask for the issue they are on, and comments that only sound like it."""

import time

import pytest

from tools.tracker.claims import asks


@pytest.mark.parametrize(
    "body",
    [
        "I'd like to work on this issue.",
        "Hi @maintainer, I would love to take this up!",
        "I\u2019m new to open source and would like to work on this issue",
        "Interested in fixing this one",
        "Can I take this?",
        "Could you please assign this issue to me?",
        "May I be assigned?",
        "Mind if I pick this up?",
        "Let me take this one.",
        "I'll take this.",
        "I will work on the HLSL half of this.",
        "I'm working on this, a draft follows tomorrow.",
        "Working on this now",
        "I've started on this.",
        "dibs",
        "I have a fix with tests for this, and will open the pull request shortly.",
        "I can reproduce it on 3.9.1.\r\n\r\nWill open a PR with a fix.",
        "PR coming soon.",
        "Opened #12 to fix this.",
        "I would like to work on #5.",
        "> Is anyone on this?\n\nNo, so I'd like to take it.",
        "Is anyone working on this? If not, I'd like to take it.",
    ],
)
def test_a_comment_that_asks_for_the_issue(body):
    assert asks(body, 5)


@pytest.mark.parametrize(
    "body",
    [
        None,
        "",
        "Any update on this?",
        "Is anyone working on this?",
        "Can someone take this?",
        "Can you fix this?",
        "Please fix this, it blocks our release.",
        "Would love to see this in the next release.",
        "Let me know if you want to work on this.",
        "Grace is working on this.",
        "@grace working on this?",
        "They have a fix and will open a pull request.",
        # Not now, no longer, or perhaps.
        "I haven't started on this.",
        "I don't want to work on this.",
        "I'd love to take this but I don't have the time.",
        "I won't be able to work on this any more.",
        "I'm no longer working on this.",
        "I tried to fix this but gave up.",
        "Maybe I will work on this some day.",
        # A question about the work, or another kind of help.
        "How do I work on this?",
        "What should I fix here?",
        "I'd like to take a look at the output first.",
        "I'd be happy to provide more information.",
        "I can reproduce this and will attach the file.",
        # Another issue, or the project as a whole.
        "I'd like to work on #12 instead.",
        "I would like to contribute to this project.",
        # Words the writer quotes.
        "> I'd like to work on this.\n\nGreat, thank you!",
        "On Monday, Grace wrote:\nI'd like to work on this.",
        "Comment `I'll take this` to have it assigned.",
        "```\nI'll take this\n```",
        "<!-- I'll take this -->",
    ],
)
def test_a_comment_that_only_sounds_like_it(body):
    assert not asks(body, 5)


@pytest.mark.parametrize(
    "unit", ["i to ", "i can to i ", "i'll work the ", "i have a small ", "<!--", "> "]
)
def test_the_longest_comment_github_accepts_is_read_quickly(unit):
    body = unit * (65_536 // len(unit))
    started = time.process_time()
    assert not asks(body, 5)
    assert not asks("\n".join(body[i : i + 299] for i in range(0, 65_000, 299)), 5)
    assert time.process_time() - started < 10
