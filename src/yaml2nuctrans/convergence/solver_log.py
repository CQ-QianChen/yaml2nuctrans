"""Parse an OGS run log for nonlinear-solver and time-stepping health."""

import re
from pathlib import Path

_STEP_PATTERN = re.compile(r"Time step #(\d+) started")
_ITERATION_PATTERN = re.compile(r"Iteration #(\d+) started")
_ERROR_PATTERN = re.compile(
    r"\b(error|critical|not converge|diverge|failed)\b", re.IGNORECASE
)
# Warnings such as "OMP_NUM_THREADS is not set" are listed, but are no
# sign of a failed run.
_WARNING_PATTERN = re.compile(r"\bwarning\b", re.IGNORECASE)
_ACCEPTED_REJECTED_PATTERN = re.compile(
    r"accepted steps are (\d+), and the rejected steps are (\d+)"
)


def check_solver_convergence(log_path):
    """Summary of an OGS out.log: {"accepted_steps", "rejected_steps",
    "iterations_per_step" ({step: Picard iterations}), "max_iterations_used",
    "error_lines", "warning_lines"}."""
    lines = Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()

    current_step = None
    iterations_per_step = {}
    error_lines = []
    warning_lines = []
    accepted_steps = rejected_steps = None

    for line in lines:
        step_match = _STEP_PATTERN.search(line)
        if step_match:
            current_step = int(step_match.group(1))
            iterations_per_step.setdefault(current_step, 0)
            continue

        iteration_match = _ITERATION_PATTERN.search(line)
        if iteration_match and current_step is not None:
            iterations_per_step[current_step] = max(
                iterations_per_step[current_step],
                int(iteration_match.group(1)),
            )

        accepted_rejected_match = _ACCEPTED_REJECTED_PATTERN.search(line)
        if accepted_rejected_match:
            accepted_steps = int(accepted_rejected_match.group(1))
            rejected_steps = int(accepted_rejected_match.group(2))

        if _ERROR_PATTERN.search(line):
            error_lines.append(line.strip())
        elif _WARNING_PATTERN.search(line):
            warning_lines.append(line.strip())

    return {
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "iterations_per_step": iterations_per_step,
        "max_iterations_used": max(iterations_per_step.values(), default=0),
        "error_lines": error_lines,
        "warning_lines": warning_lines,
    }


def solver_problems(summary, max_iter_allowed):
    """Why a run may not have converged, from its `check_solver_convergence`
    summary: it did not finish, or it has rejected steps, steps at the
    iteration limit or error lines. Empty for a healthy run."""
    problems = []
    if summary["accepted_steps"] is None:
        problems.append("the log has no final step count: the run may not have finished")
    if summary["rejected_steps"]:
        problems.append(f"{summary['rejected_steps']} rejected step(s)")
    steps_at_limit = sorted(
        step
        for step, iterations in summary["iterations_per_step"].items()
        if iterations >= max_iter_allowed
    )
    if steps_at_limit:
        problems.append(
            f"{len(steps_at_limit)} step(s) hit the iteration limit without "
            f"necessarily converging: {steps_at_limit[:10]}"
            f"{'...' if len(steps_at_limit) > 10 else ''}"
        )
    if summary["error_lines"]:
        problems.append(
            f"{len(summary['error_lines'])} error line(s) in the log, the first: "
            f"{summary['error_lines'][0]}"
        )
    return problems


def solver_convergence_report(log_path, max_iter_allowed, name=None):
    """(summary text of one OGS run's log, whether `solver_problems` finds
    nothing). Steps that used `max_iter_allowed` Picard iterations may have
    stopped without converging."""
    summary = check_solver_convergence(log_path)
    problems = solver_problems(summary, max_iter_allowed)
    lines = [
        f"Solver convergence summary ({name or log_path}):",
        f"  accepted steps: {summary['accepted_steps']}",
        f"  rejected steps: {summary['rejected_steps']}",
        f"  max Picard iterations used in any step: "
        f"{summary['max_iterations_used']} (limit: {max_iter_allowed})",
        *(f"  WARNING: {problem}" for problem in problems),
    ]
    if not problems:
        lines.append(
            "  All time steps converged within the iteration limit, with no error line."
        )
    for kind in ("error", "warning"):
        found = summary[f"{kind}_lines"]
        if found:
            lines.append(f"  {len(found)} {kind} line(s) in the log:")
            lines.extend(f"    {line}" for line in found[:10])
    return "\n".join(lines), not problems


def print_solver_convergence(log_path, max_iter_allowed):
    """Print `solver_convergence_report` for one OGS run's log."""
    print("\n" + solver_convergence_report(log_path, max_iter_allowed)[0])
