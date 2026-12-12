"""Interactive evaluation runner for Boot-to-Browser tasks.

Examples (run from the project folder, inside the venv):
    python eval/run_eval.py --demo --repeat 10 --no-grounding   # reliability tally
    python eval/run_eval.py --only demo_wikipedia               # one task
    python eval/run_eval.py                                     # full 15-task suite

Writes eval/results.csv, eval/summary.md, and fills the README results table.
"""

import argparse
import csv
import json
import re
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

# Allow "python eval/run_eval.py" (the script's own folder is eval/, not the project).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main  # noqa: E402

RESULTS_PATH = Path(__file__).parent / "results.csv"
SUMMARY_PATH = Path(__file__).parent / "summary.md"
README_PATH = PROJECT_ROOT / "README.md"
TASKS_PATH = Path(__file__).parent / "tasks.yaml"
ACTION_LOG = Path("logs") / "actions.jsonl"


def load_tasks(path: Path | None = None) -> list[dict[str, object]]:
    """Load evaluation tasks from YAML."""
    import yaml

    task_path = path or TASKS_PATH
    with task_path.open("r", encoding="utf-8") as task_file:
        data = yaml.safe_load(task_file)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError("Invalid evaluation task file")
    return data["tasks"]


def resolve_goal(goal: str) -> str:
    """Replace {project} with the project folder as a file:/// URL."""
    return goal.replace("{project}", PROJECT_ROOT.as_uri())


def _read_action_log() -> list[dict[str, object]]:
    """Read all action JSONL records."""
    if not ACTION_LOG.exists():
        return []
    records: list[dict[str, object]] = []
    with ACTION_LOG.open("r", encoding="utf-8") as log_file:
        for line in log_file:
            if line.strip():
                records.append(json.loads(line))
    return records


def ask_grounding() -> str:
    """Ask whether an executed click was correctly grounded."""
    while True:
        reply = input("Was the last click correctly grounded? [y/n/s(skip)]: ").strip().lower()
        if reply in {"y", "n", "s", "skip"}:
            return "skip" if reply == "s" else reply
        print("Please enter y, n, or s.")


def _percentile(values: list[float], percentile: float) -> float:
    """Calculate a percentile with a simple nearest-rank method."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def ask_success(task: dict[str, object]) -> bool:
    """Ask a human whether the task really succeeded (the agent can be wrong)."""
    check = task.get("success_check", "the goal is visibly achieved")
    while True:
        reply = input(f"Did it succeed? ({check}) [y/n]: ").strip().lower()
        if reply in {"y", "n"}:
            return reply == "y"
        print("Please enter y or n.")


def run_evaluation(
    tasks: list[dict[str, object]] | None = None,
    runner: Callable[[str], dict[str, object]] = main.run_task,
    grounding_prompt: Callable[[], str] | None = ask_grounding,
    success_prompt: Callable[[dict[str, object]], bool] | None = None,
    setup_prompt: Callable[[dict[str, object], int], None] | None = None,
    repeat: int = 1,
) -> list[dict[str, object]]:
    """Run each task `repeat` times and return one result row per run.

    completed = the agent reported done AND (if success_prompt is given) a human agreed.
    """
    task_list = tasks or load_tasks()
    rows: list[dict[str, object]] = []

    runs = [(task, run) for task in task_list for run in range(1, repeat + 1)]
    for task, run in runs:
        goal = resolve_goal(str(task["goal"]))
        if setup_prompt is not None:
            setup_prompt(task, run)
        baseline_count = len(_read_action_log())
        result = runner(goal)
        action_records = _read_action_log()[baseline_count:]

        grounding_correct = 0
        grounding_total = 0
        for record in action_records:
            action = record.get("action")
            if grounding_prompt is None:
                break
            if not isinstance(action, dict) or action.get("action") != "click":
                continue
            answer = grounding_prompt()
            if answer != "skip":
                grounding_correct += int(answer == "y")
                grounding_total += 1

        status = str(result.get("status", "failed"))
        completed = status == "done"
        if completed and success_prompt is not None:
            completed = success_prompt(task)
        steps = int(result.get("steps", 0))
        latencies = result.get("latencies", {})
        latency_map = latencies if isinstance(latencies, dict) else {}

        repeated_actions: list[tuple[object, object, object]] = []
        retries = 0
        for record in action_records:
            action = record.get("action")
            if isinstance(action, dict):
                signature = (action.get("action"), action.get("target_id"), action.get("text"))
                if repeated_actions and repeated_actions[-1] == signature:
                    retries += 1
                repeated_actions.append(signature)

        rows.append(
            {
                "id": task["id"],
                "run": run,
                "goal": goal,
                "status": status,
                "completed": completed,
                "steps": steps,
                "retries": retries,
                "latencies_ms": json.dumps(latency_map),
                "grounding_correct": grounding_correct,
                "grounding_total": grounding_total,
            }
        )

    return rows


def summarize(rows: list[dict[str, object]]) -> dict[str, float]:
    """Calculate grounding, completion, and latency summary statistics."""
    completed = sum(1 for row in rows if row["completed"])
    task_latencies: list[float] = []
    stage_latencies: list[float] = []

    grounding_correct = sum(int(row.get("grounding_correct", 0)) for row in rows)
    grounding_total = sum(int(row.get("grounding_total", 0)) for row in rows)

    for row in rows:
        latency_map = json.loads(str(row.get("latencies_ms", "{}")))
        task_total = 0.0
        for stage_latency in latency_map.values():
            if isinstance(stage_latency, int | float):
                value = float(stage_latency)
                stage_latencies.append(value)
                task_total += value
        if task_total:
            task_latencies.append(task_total)

    return {
        "grounding_accuracy": (grounding_correct / grounding_total * 100) if grounding_total > 0 else 0.0,
        "task_completion": (completed / len(rows) * 100) if rows else 0.0,
        "latency_median_ms": statistics.median(stage_latencies) if stage_latencies else 0.0,
        "latency_p90_ms": _percentile(stage_latencies, 0.9),
        "task_latency_median_ms": statistics.median(task_latencies) if task_latencies else 0.0,
        "task_latency_p90_ms": _percentile(task_latencies, 0.9),
    }


def write_results(rows: list[dict[str, object]], path: Path | None = None) -> None:
    """Write evaluation rows to CSV."""
    result_path = path or RESULTS_PATH
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "run", "goal", "status", "completed", "steps", "retries", "latencies_ms",
        "grounding_correct", "grounding_total",
    ]
    with result_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: dict[str, float]) -> None:
    """Print the evaluation summary."""
    print(f"Grounding accuracy: {summary['grounding_accuracy']:.1f}%")
    print(f"Task completion rate: {summary['task_completion']:.1f}%")
    print(f"Median latency per stage: {summary['latency_median_ms']:.1f} ms")
    print(f"P90 latency per stage: {summary['latency_p90_ms']:.1f} ms")
    print(f"Median latency per task: {summary['task_latency_median_ms']:.1f} ms")
    print(f"P90 latency per task: {summary['task_latency_p90_ms']:.1f} ms")


def pass_counts(rows: list[dict[str, object]]) -> dict[str, tuple[int, int]]:
    """Return {task id: (passes, runs)} for the reliability tally."""
    counts: dict[str, tuple[int, int]] = {}
    for row in rows:
        passes, runs = counts.get(str(row["id"]), (0, 0))
        counts[str(row["id"])] = (passes + int(bool(row["completed"])), runs + 1)
    return counts


def _metric_rows(rows: list[dict[str, object]], summary: dict[str, float]) -> list[str]:
    """Markdown rows for the results table; rows with no measurement are left out."""
    grounding_total = sum(int(row.get("grounding_total", 0)) for row in rows)
    lines = [
        f"| Task runs evaluated | {len(rows)} ({len(pass_counts(rows))} tasks) |",
        f"| Task completion rate | {summary['task_completion']:.0f}% |",
    ]
    if grounding_total:
        lines.append(
            f"| Grounding accuracy | {summary['grounding_accuracy']:.0f}% "
            f"({grounding_total} clicks checked) |"
        )
    if summary["latency_median_ms"]:
        lines += [
            f"| Median latency per stage | {summary['latency_median_ms']:.0f} ms |",
            f"| P90 latency per stage | {summary['latency_p90_ms']:.0f} ms |",
            f"| Median latency per task | {summary['task_latency_median_ms']:.0f} ms |",
            f"| P90 latency per task | {summary['task_latency_p90_ms']:.0f} ms |",
        ]
    return lines


def write_summary(
    rows: list[dict[str, object]], summary: dict[str, float], path: Path | None = None
) -> Path:
    """Write eval/summary.md: the metrics table plus a pass count per task."""
    summary_path = path or SUMMARY_PATH
    lines = ["# Evaluation summary", "", "| Metric | Result |", "|---|---:|"]
    lines += _metric_rows(rows, summary)
    lines += ["", "## Reliability per task", "", "| Task | Passes | Keep in live demo? |",
              "|---|---:|---|"]
    for task_id, (passes, runs) in pass_counts(rows).items():
        keep = "yes" if runs and passes / runs >= 0.8 else "no (video only)"
        lines.append(f"| {task_id} | {passes}/{runs} | {keep} |")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def update_readme(
    rows: list[dict[str, object]], summary: dict[str, float], path: Path | None = None
) -> bool:
    """Replace the README 'Evaluation results' table with measured numbers."""
    readme_path = path or README_PATH
    text = readme_path.read_text(encoding="utf-8")
    table = "\n".join(["| Metric | Result |", "|---|---:|", *_metric_rows(rows, summary)])
    pattern = re.compile(r"(## Evaluation results\n\n)(\|.*?\n)(?=\n|$)", re.DOTALL)
    if not pattern.search(text):
        return False
    readme_path.write_text(pattern.sub(lambda m: m.group(1) + table + "\n", text, 1),
                           encoding="utf-8")
    return True


def main() -> None:
    """Run the interactive evaluation and write CSV, summary and README table."""
    parser = argparse.ArgumentParser(description="Boot-to-Browser evaluation")
    parser.add_argument("--only", help="comma-separated task ids to run")
    parser.add_argument("--demo", action="store_true", help="run only the demo tasks")
    parser.add_argument("--repeat", type=int, default=1, help="runs per task (e.g. 10)")
    parser.add_argument("--no-grounding", action="store_true", help="skip per-click y/n")
    parser.add_argument("--trust-agent", action="store_true",
                        help="count 'done' as success without asking you")
    args = parser.parse_args()

    tasks = load_tasks()
    if args.demo:
        tasks = [task for task in tasks if task.get("demo")]
    if args.only:
        wanted = {task_id.strip() for task_id in args.only.split(",")}
        tasks = [task for task in tasks if task["id"] in wanted]
    if not tasks:
        print("No tasks matched.")
        return

    def setup(task: dict[str, object], run: int) -> None:
        input(f"\n[{task['id']} run {run}/{args.repeat}] Start state: "
              f"{task.get('start_state', 'any')}. Press Enter to start...")

    main_module_setup()
    rows = run_evaluation(
        tasks=tasks,
        grounding_prompt=None if args.no_grounding else ask_grounding,
        success_prompt=None if args.trust_agent else ask_success,
        setup_prompt=setup,
        repeat=args.repeat,
    )
    summary = summarize(rows)
    write_results(rows)
    print_summary(summary)
    print(f"Summary written to {write_summary(rows, summary)}")
    if update_readme(rows, summary):
        print("README 'Evaluation results' table updated.")


def main_module_setup() -> None:
    """Start logging and the kill switch, as the real co-pilot does."""
    from safety.killswitch import start_killswitch
    from utils.log_setup import setup_logging

    setup_logging()
    start_killswitch()


if __name__ == "__main__":
    main()
