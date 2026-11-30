"""Compare a short Base rerun with the published v2 Base rows, image by image.

    python server_bundle/scripts/compare_base_check.py --ref reference/v2 --new outputs/eval/v2_check

For each task, counts the images whose triage diagnosis, report diagnosis, final class and
route match the reference row for the same image. Exit status 0 when every task has at
most --max_mismatch final-class and triage mismatches, else 3: the new hardware/software
does not reproduce Base closely enough, so Base should be rerun there before the
ablation is compared with it.
"""
import argparse
import json
import sys
from pathlib import Path

TASKS = ["binary_tumor", "multiclass_tumor", "ms", "stroke"]


def rows(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error") is None and r.get("image_path"):
            out[r["image_path"]] = r
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ref", required=True, help="dir with <task>_base.jsonl (published v2 Base)")
    p.add_argument("--new", required=True, help="dir with <task>_base.jsonl (the rerun)")
    p.add_argument("--max_mismatch", type=int, default=1,
                   help="mismatches per task (triage or final class) still counted as reproduced")
    args = p.parse_args(argv)

    ok = True
    for task in TASKS:
        ref_path, new_path = Path(args.ref) / f"{task}_base.jsonl", Path(args.new) / f"{task}_base.jsonl"
        if not new_path.exists():
            print(f"{task}: no rerun file {new_path}")
            ok = False
            continue
        ref, new = rows(ref_path), rows(new_path)
        common = [k for k in new if k in ref]
        def same(field):
            return sum(ref[k].get(field) == new[k].get(field) for k in common)
        tri, rep = same("medgemma_diagnosis"), same("final_medgemma_diagnosis")
        fin, route = same("predicted_class"), same("routing_path")
        n = len(common)
        task_ok = n > 0 and n - tri <= args.max_mismatch and n - fin <= args.max_mismatch
        ok &= task_ok
        print(f"{task}: n={n}  triage {tri}/{n}  report dx {rep}/{n}  final class {fin}/{n}  "
              f"route {route}/{n}  -> {'REPRODUCED' if task_ok else 'DIFFERS'}")
    print("RESULT:", "REPRODUCED" if ok else "DIFFERS")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
