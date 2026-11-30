"""Print '<step>: <n>/500' for each step name (<system>_<task>), counting the distinct
images with a non-error row in outputs/eval/v2/<task>_<system>.jsonl."""
import json
import sys

for step in sys.argv[1:]:
    system, task = step.split("_", 1)
    seen = set()
    try:
        with open(f"outputs/eval/v2/{task}_{system}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("error") is None:
                    seen.add(row.get("image_path"))
    except FileNotFoundError:
        pass
    print(f"{step}: {len(seen)}/500")
