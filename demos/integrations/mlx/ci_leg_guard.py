"""Spell how a grouped heavy MLX job runs only the legs the plan selects.

The ``ci-plan`` job writes the heavy legs a change can affect to its ``legs``
output as a JSON list. A job whose matrix has a ``group`` axis runs one leg per
group and platform, and a job-level ``if`` cannot read the matrix, so such a job
selects its legs itself:

* its environment sets ``LEG_SELECTED`` to ``true`` or ``false`` from the
  ``legs`` output and the leg's group (``leg_environment``);
* a leg the plan did not select runs on ``UNSELECTED_RUNNER`` instead of its
  matrix runner (``leg_runner``), so it never holds a macOS or Windows runner;
* its first step, ``CHECK_STEP``, fails a nightly or dispatched run, which
  selects every leg, when a leg reads as unselected, and any run whose
  variable is neither value, so a broken spelling cannot skip legs silently;
* every later step carries ``STEP_GUARD``, except a step limited to one of
  ``UNSELECTED_PLATFORMS``, which skips on the unselected runner by itself.

``ci_legs`` compares leg definitions without this selection (``unselected``):
it only lets a leg the plan did not select skip, and a selected leg runs the
same steps as before. This module reads no files.
"""

LEGS_OUTPUT = "needs.ci-plan.outputs.legs"
LEG_SELECTED = "MLX_LEG_SELECTED"
STEP_GUARD = f"env.{LEG_SELECTED} == 'true'"
UNSELECTED_RUNNER = "ubuntu-latest"
UNSELECTED_PLATFORMS = ("macOS", "Windows")
CHECK_STEP = {
    "name": "Check the MLX leg selection",
    "shell": "bash",
    "run": (
        "set -euo pipefail\n"
        f'echo "Leg selected by the MLX plan: ${{{LEG_SELECTED}}}"\n'
        f'case "${{GITHUB_EVENT_NAME}}:${{{LEG_SELECTED}}}" in\n'
        "  schedule:true | workflow_dispatch:true) ;;\n"
        "  schedule:* | workflow_dispatch:*)\n"
        '    echo "A nightly or dispatched MLX run selects every leg" >&2\n'
        "    exit 1 ;;\n"
        "  *:true | *:false) ;;\n"
        "  *)\n"
        f'    echo "{LEG_SELECTED} must be true or false" >&2\n'
        "    exit 1 ;;\n"
        "esac\n"
    ),
}


def leg_name(job, group):
    """Return the name of the leg that runs ``group`` of ``job`` (``ci_legs``)."""
    return f"{job}[{group}]"


def leg_selected(job):
    """Return the expression that is true when the plan selects a leg of ``job``.

    It names the leg as ``leg_name`` does, with the group of the leg it runs in.
    """
    return (
        f"contains(fromJSON({LEGS_OUTPUT}), "
        f"format('{leg_name(job, '{0}')}', matrix.group))"
    )


def leg_environment(job):
    """Return the job-level ``LEG_SELECTED`` value of ``job``."""
    return f"${{{{ {leg_selected(job)} }}}}"


def leg_runner(job):
    """Return the ``runs-on`` of ``job``: its matrix runner when selected."""
    return f"${{{{ {leg_selected(job)} && matrix.os || '{UNSELECTED_RUNNER}' }}}}"


def guarded(condition):
    """Return a step's ``if`` that also requires its leg to be selected."""
    condition = str(condition or "").strip()
    if not condition:
        return STEP_GUARD
    if "||" in condition:
        # ``&&`` binds tighter than ``||``: the guard must cover every branch.
        condition = f"({condition})"
    return f"{condition} && {STEP_GUARD}"


def unguarded(condition):
    """Return a step's ``if`` without ``STEP_GUARD``: the inverse of ``guarded``.

    A condition that ``guarded`` did not spell is returned unchanged.
    """
    condition = str(condition or "").strip()
    if condition == STEP_GUARD:
        return ""
    suffix = f" && {STEP_GUARD}"
    if not condition.endswith(suffix):
        return condition
    condition = condition[: -len(suffix)]
    if condition.startswith("(") and condition.endswith(")") and "||" in condition:
        inner = condition[1:-1]
        if _balanced(inner):
            return inner
    return condition


def unselected(name, job):
    """Return ``job`` without the leg selection this module spells for it.

    The ``LEG_SELECTED`` variable, the ``leg_runner`` runner, ``CHECK_STEP``
    and each ``STEP_GUARD`` are removed. Any other spelling is kept, so it
    reads as a change.
    """
    job = dict(job)
    env = job.get("env")
    if isinstance(env, dict) and env.get(LEG_SELECTED) == leg_environment(name):
        job["env"] = {key: value for key, value in env.items() if key != LEG_SELECTED}
    if job.get("runs-on") == leg_runner(name):
        job["runs-on"] = "${{ matrix.os }}"
    if "steps" not in job:
        return job
    steps = []
    for step in job["steps"] or []:
        if step == CHECK_STEP:
            continue
        if isinstance(step, dict) and "if" in step:
            step = dict(step)
            condition = unguarded(step.pop("if"))
            if condition:
                step["if"] = condition
        steps.append(step)
    job["steps"] = steps
    return job


def _balanced(text):
    depth = 0
    for character in text:
        depth += {"(": 1, ")": -1}.get(character, 0)
        if depth < 0:
            return False
    return depth == 0
