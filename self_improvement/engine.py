"""Offline self-improvement controller for the navigation runtime."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK_COUNT = 50
ROUNDS = 5
CANDIDATES_PER_ROUND = 3
SEED = 20261128
GPU = 0
SCENES = ROOT / "data" / "scene_datasets"

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "diagnosis": {"type": "string"},
        "candidates": {
            "type": "array",
            "minItems": CANDIDATES_PER_ROUND,
            "maxItems": CANDIDATES_PER_ROUND,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    key: {"type": "string"}
                    for key in (
                        "category", "mechanism", "evidence", "competing_explanation",
                        "prediction", "control_risk", "falsifier", "patch",
                    )
                },
                "required": [
                    "category", "mechanism", "evidence", "competing_explanation",
                    "prediction", "control_risk", "falsifier", "patch",
                ],
            },
        },
    },
    "required": ["diagnosis", "candidates"],
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(root):
    files = sorted(
        path
        for folder in (Path(root) / "eval", Path(root) / "config")
        for path in folder.rglob("*")
        if path.is_file() and path.suffix in (".py", ".yaml", ".json", ".txt")
    )
    return {str(path.relative_to(root)): file_sha256(path) for path in files}


def source_ignore(_directory, names):
    ignored = {
        ".git", ".codex", ".claude", "__pycache__", ".pytest_cache", ".venv",
        ".env", "data", "outputs", "output", "experiments",
    }
    return [
        name for name in names
        if name in ignored or name.startswith(".env.")
    ]


def copy_source(target, parent=None):
    target = Path(target)
    if target.exists():
        return target
    origin = Path(parent) if parent else ROOT
    shutil.copytree(origin, target, ignore=source_ignore)
    return target


def write_version_manifest(path, version, parent=None):
    write_json(Path(path) / "version.json", {
        "version": version,
        "parent": parent,
        "source_hashes": source_hashes(path),
    })


def run_version(campaign, version, project, task_file, dataset):
    output_root = Path(campaign) / "runs" / version
    log = Path(campaign) / "logs" / f"{version}.log"
    output_root.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    command = [
        sys.executable, "-m", "eval",
        "--registration", str(Path(task_file).resolve()),
        "--data-path", str(Path(dataset).resolve()),
        "--scenes-dir", str(SCENES.resolve()),
        "--episode", "all", "--gpu", str(GPU),
        "--output-root", str(output_root.resolve()),
    ]
    with log.open("a", encoding="utf-8") as stream:
        return subprocess.run(
            command, cwd=project, env=env,
            stdout=stream, stderr=subprocess.STDOUT,
        ).returncode


def collect_results(campaign, version, tasks):
    root = Path(campaign) / "runs" / version
    wanted = {str(task["id"]) for task in tasks}
    found = {}
    for path in root.rglob("result.json"):
        value = read_json(path)
        episode = str(value.get("episode_id", ""))
        if episode in wanted:
            if episode in found:
                raise ValueError(f"Duplicate result for episode {episode}")
            found[episode] = {"value": value, "path": str(path)}
    missing = sorted(wanted - set(found))
    if missing:
        raise RuntimeError(
            f"{version} has {len(missing)} unfinished tasks; inspect logs and resume"
        )
    return found


def row(record):
    value = record["value"]
    return {
        "status": value.get("status"),
        "success": float(value.get("success", 0)),
        "spl": float(value.get("spl", 0)),
        "steps": value.get("steps"),
        "decisions": value.get("decisions"),
        "path": record["path"],
    }


def cohort_summary(rows):
    values = list(rows.values())
    if not values:
        raise ValueError("Cannot summarize an empty cohort")
    return {
        "tasks": len(values),
        "successes": sum(item["success"] for item in values),
        "sr": sum(item["success"] for item in values) / len(values),
        "spl": sum(item["spl"] for item in values) / len(values),
    }


def trace_summary(result_path):
    run = Path(result_path).parent
    trace_path = run / "trajectory.json"
    if not trace_path.exists():
        trace_path = run / "trajectory.partial.json"
    if not trace_path.exists():
        return {"trace": None, "decisions": []}
    trace = read_json(trace_path)
    decisions = []
    for item in trace:
        output = item.get("output", {})
        decisions.append({
            "decision": item.get("decision"),
            "frame": item.get("frame", item.get("step")),
            "stage": output.get("stage"),
            "skill": output.get("skill"),
            "maneuver": output.get("maneuver"),
            "note": str(output.get("note", ""))[:240],
            "actual_actions": [
                action.get("action")
                for action in item.get("execution", {}).get("actual", [])
            ],
        })
    return {"trace": str(trace_path), "decisions": decisions}


def analyze(campaign, version, tasks, results, round_number):
    task_lookup = {str(task["id"]): task for task in tasks}
    failures = []
    controls = []
    for episode, record in results.items():
        value = record["value"]
        item = row(record)
        if value.get("success"):
            controls.append({"episode": episode, "outcome": item})
            continue
        failures.append({
            "episode": episode,
            "scene": task_lookup[episode]["scene"],
            "instruction": task_lookup[episode]["instruction"],
            "outcome": item,
            "trace": trace_summary(record["path"]),
        })
    analysis = {
        "round": round_number,
        "parent": version,
        "parent_summary": cohort_summary({key: row(value) for key, value in results.items()}),
        "failure_count": len(failures),
        "failures": failures,
        "controls": controls,
    }
    write_json(Path(campaign) / "analysis" / f"round_{round_number:02d}.json", analysis)
    return analysis


def author_prompt(project, analysis, round_number, previous):
    return (
        "You are the offline improvement author for a vision navigation runtime.\n"
        "Inspect the parent source under PARENT_SOURCE and the complete failure "
        "artifacts in ANALYSIS. Group failures by observable mechanism. Return "
        "exactly three independent candidates in one JSON object. Each candidate "
        "must contain one general mechanism and a unified diff patch against the "
            "same parent. Patches may change only eval/ or config/. Do not use episode "
        "IDs, scene names, reference paths, hidden simulator state, goals, or score "
        "feedback in runtime decisions. Keep the model, sensors, automatic uniform "
            "historical memory, action horizon, and scorer fixed. Do not claim a gain "
        "before replay. The patch must apply with `patch -p1` from PARENT_SOURCE.\n"
        f"ROUND={round_number}\nPARENT_SOURCE={project}\n"
        f"PREVIOUS_ROUNDS={json.dumps(previous, ensure_ascii=False)}\n"
        f"ANALYSIS={json.dumps(analysis, ensure_ascii=False)}\n"
        "Return only JSON matching the supplied schema."
    )


def propose(campaign, project, analysis, round_number, previous):
    destination = Path(campaign) / "proposals" / f"round_{round_number:02d}.json"
    if destination.exists():
        return read_json(destination)
    schema_path = Path(campaign) / "proposals" / "schema.json"
    raw_path = Path(campaign) / "proposals" / f"round_{round_number:02d}.raw.json"
    write_json(schema_path, SCHEMA)
    command = [
        "codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check",
        "--output-schema", str(schema_path), "--output-last-message", str(raw_path), "-",
    ]
    result = subprocess.run(
        command, cwd=project,
        input=author_prompt(project, analysis, round_number, previous),
        text=True, capture_output=True, timeout=1800,
    )
    if result.returncode or not raw_path.exists():
        raise RuntimeError(f"Author failed: {result.stderr[-800:]}")
    batch = read_json(raw_path)
    candidates = batch.get("candidates", [])
    if len(candidates) != CANDIDATES_PER_ROUND:
        raise ValueError("Author must return three candidates")
    if len({candidate["category"] for candidate in candidates}) != len(candidates):
        raise ValueError("Candidates must use distinct mechanisms")
    write_json(destination, batch)
    return batch


def patch_paths(patch):
    paths = set()
    for line in patch.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            value = line[6:].split("\t", 1)[0]
            if value != "/dev/null":
                paths.add(value)
    return paths


def apply_candidate(campaign, parent_project, name, proposal):
    target = copy_source(Path(campaign) / "versions" / name, parent_project)
    patch_text = proposal["patch"]
    paths = patch_paths(patch_text)
    if not paths or any(
        path.startswith("/") or ".." in Path(path).parts
        or not (path.startswith("eval/") or path.startswith("config/"))
        for path in paths
    ):
        raise ValueError("Candidate patch may change only eval/ or config/")
    patch_file = Path(campaign) / "proposals" / f"{name}.patch"
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    if patch_file.exists() and patch_file.read_text(encoding="utf-8") != patch_text:
        raise ValueError(f"Saved patch changed: {name}")
    if not patch_file.exists():
        patch_file.write_text(patch_text, encoding="utf-8")
    marker = target / ".candidate_applied.json"
    identity = {"parent": str(parent_project), "patch_sha256": file_sha256(patch_file)}
    if marker.exists():
        if read_json(marker) != identity:
            raise ValueError(f"Candidate identity changed: {name}")
        return target
    check = subprocess.run(
        ["patch", "-p1", "--dry-run", "--forward", "--batch"],
        cwd=target, input=patch_text, text=True, capture_output=True,
    )
    if check.returncode:
        raise RuntimeError(f"Invalid candidate patch {name}: {check.stderr[-800:]}")
    subprocess.run(
        ["patch", "-p1", "--forward", "--batch"],
        cwd=target, input=patch_text, text=True, capture_output=True, check=True,
    )
    compile_result = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", "eval"],
        cwd=target, capture_output=True, text=True,
    )
    if compile_result.returncode:
        raise RuntimeError(f"Candidate does not compile: {name}: {compile_result.stderr}")
    write_version_manifest(target, name, str(parent_project))
    write_json(marker, identity)
    return target


def compare(parent, candidate):
    repaired = [
        episode for episode in parent
        if not parent[episode]["success"] and candidate[episode]["success"]
    ]
    regressions = [
        episode for episode in parent
        if parent[episode]["success"] and not candidate[episode]["success"]
    ]
    return {
        "parent_successes": sum(row["success"] for row in parent.values()),
        "candidate_successes": sum(row["success"] for row in candidate.values()),
        "repairs": repaired,
        "regressions": regressions,
        "net": len(repaired) - len(regressions),
        "candidate_spl": sum(row["spl"] for row in candidate.values()) / len(candidate),
    }


def run(campaign, task_file, dataset):
    campaign = Path(campaign)
    campaign.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": str(Path(dataset).resolve()),
        "dataset_sha256": file_sha256(dataset),
        "scenes": str(SCENES.resolve()),
        "tasks": TASK_COUNT,
        "seed": SEED,
        "rounds": ROUNDS,
        "candidates_per_round": CANDIDATES_PER_ROUND,
        "source_hashes": source_hashes(ROOT),
    }
    config_file = campaign / "run_config.json"
    if config_file.exists() and read_json(config_file) != config:
        raise ValueError("Existing output was created with a different configuration")
    write_json(config_file, config)

    v0 = copy_source(campaign / "versions" / "v0")
    if not (v0 / "version.json").exists():
        write_version_manifest(v0, "v0")
    tasks = read_json(task_file)["tasks"]
    ledger_path = campaign / "ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else []
    parent = "v0"

    for round_number in range(1, ROUNDS + 1):
        if len(ledger) >= round_number:
            saved = ledger[round_number - 1]
            if saved["parent"] != parent:
                raise ValueError("Saved version lineage changed")
            parent = saved["selected"]
            continue

        parent_project = campaign / "versions" / parent
        code = run_version(campaign, parent, parent_project, task_file, dataset)
        if code not in (0, 2):
            raise RuntimeError(f"{parent} evaluation failed with exit code {code}")
        parent_results = collect_results(campaign, parent, tasks)
        analysis = analyze(campaign, parent, tasks, parent_results, round_number)
        if analysis["failure_count"] == 0:
            ledger.append({
                "round": round_number,
                "parent": parent,
                "candidates": [],
                "selected": parent,
                "selection": "no parent failures",
            })
            write_json(ledger_path, ledger)
            break
        previous = ledger[-1] if ledger else []
        batch = propose(campaign, parent_project, analysis, round_number, previous)
        parent_rows = {episode: row(value) for episode, value in parent_results.items()}
        candidates = []
        for index, proposal in enumerate(batch["candidates"], 1):
            name = f"r{round_number:02d}_c{index:02d}"
            project = apply_candidate(campaign, parent_project, name, proposal)
            code = run_version(campaign, name, project, task_file, dataset)
            if code not in (0, 2):
                raise RuntimeError(f"{name} evaluation failed with exit code {code}")
            results = collect_results(campaign, name, tasks)
            candidate_rows = {episode: row(value) for episode, value in results.items()}
            verdict = compare(parent_rows, candidate_rows)
            write_json(campaign / "comparisons" / f"{name}.json", verdict)
            candidates.append({"id": name, "category": proposal["category"], "verdict": verdict})

        viable = [item for item in candidates if item["verdict"]["net"] > 0]
        winner = max(
            viable,
            key=lambda item: (
                item["verdict"]["net"],
                item["verdict"]["candidate_successes"],
                item["verdict"]["candidate_spl"],
            ),
            default=None,
        )
        selected = winner["id"] if winner else parent
        ledger.append({
            "round": round_number,
            "parent": parent,
            "candidates": candidates,
            "selected": selected,
            "selection": "repairs minus regressions",
        })
        write_json(ledger_path, ledger)
        parent = selected

    write_json(campaign / "final.json", {
        "selected_version": parent,
        "rounds_completed": len(ledger),
    })
    return parent
