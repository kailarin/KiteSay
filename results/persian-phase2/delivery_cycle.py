import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from prepare import OUT, ROOT, save_json


def render_set(args, suffix, texts, strength):
    name = f"{args.label}-{suffix}"
    command = [sys.executable, str(OUT/"assess_prosody.py"), "--assets", str(args.assets),
               "--profile", str(args.profile), "--label", name, "--device", args.device,
               "--delivery", "dialogue", "--register", args.register, "--intensities", ".8", texts,
               "--accent-model", str(args.accent), "--accent-strength", ".6"]
    if strength:
        command += ["--timing-model", str(args.timing), "--timing-strength", str(strength)]
    subprocess.run(command, cwd=ROOT, check=True)
    folder = OUT/f"evaluation-{name}"
    return dict(label=name, strength=strength,
                metrics=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))["intensity-0.8"],
                records=json.loads((folder/"intensity-0.8/recognition.json").read_text(encoding="utf-8")))


def compare(candidate, baseline):
    before, after = baseline["records"], candidate["records"]
    exact_pairs = len(before) == len(after) and all(
        (a["id"], a["ipa"], a["text"]) == (b["id"], b["ipa"], b["text"]) for a,b in zip(before, after))
    same_duration = exact_pairs and all(a["seconds"] == b["seconds"] for a,b in zip(before, after))
    chars = sum(r["char_edits"] for r in after) - sum(r["char_edits"] for r in before)
    words = sum(r["word_edits"] for r in after) - sum(r["word_edits"] for r in before)
    clipped = candidate["metrics"]["clipped_samples"]
    result = dict(label=candidate["label"], strength=candidate["strength"], metrics=candidate["metrics"],
                  same_duration=same_duration, extra_char_errors=chars, extra_word_errors=words,
                  passed=bool(same_duration and not clipped and chars <= 1 and words <= 1))
    return result


def run(args):
    timing_report = json.loads(args.timing.with_name("metrics.json").read_text(encoding="utf-8"))
    validation = timing_report["epochs"][timing_report["selected_epoch"]-1]["validation"]["mae_ms"]
    test = timing_report["test"]["mae_ms"]
    report = dict(register=args.register, screening=[], confirmation={"state": "pending"}, validation_timing_mae_ms=validation,
                  heldout_timing_mae_ms=test)
    path = OUT/f"{args.label}-comparison.json"
    baseline = render_set(args,"calibration-base","--spoken-lines",0)
    report["screening_baseline"] = {"label":baseline["label"], "metrics":baseline["metrics"]}
    for weight in (.4, .7, 1.):
        key = f"{weight:g}"
        variant = render_set(args, f"calibration-{key.replace('.', '')}","--spoken-lines",weight)
        result = compare(variant,baseline)
        result["timing_improvement_ms"] = validation["base"]-validation[key]
        report["screening"].append(result)
        save_json(path,report)
    passing = [v for v in report["screening"] if v["passed"] and v["timing_improvement_ms"] > 0]
    if not passing:
        report["confirmation"] = dict(state="kept-baseline",reason="screening criteria were not met")
    else:
        winner = max(passing, key=lambda v:(v["timing_improvement_ms"],-v["extra_char_errors"],-v["extra_word_errors"]))
        weight = winner["strength"]
        blind_base = render_set(args,"confirmation-base","--rhythm-holdout",0)
        blind_candidate = render_set(args,"confirmation-candidate","--rhythm-holdout",weight)
        check = compare(blind_candidate,blind_base)
        check["timing_improvement_ms"] = test["base"]-test[f"{weight:g}"]
        accepted = check["passed"] and check["timing_improvement_ms"] > 0
        report["confirmation"] = dict(state="candidate-passed" if accepted else "kept-baseline",
                                      selected_strength=weight if accepted else 0,
                                      baseline={"label":blind_base["label"],"metrics":blind_base["metrics"]}, candidate=check)
    save_json(path,report)
    print(json.dumps(report["confirmation"],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--accent", required=True, type=Path)
    parser.add_argument("--timing", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--register", choices=("colloquial", "verbatim"), default="colloquial")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.label):
        parser.error("invalid result label")
    run(args)
