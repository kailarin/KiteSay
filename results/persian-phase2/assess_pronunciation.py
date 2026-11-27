"""Score whole-utterance phonemes and delivery decisions against reviewed references."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate import edit_count
from prepare import PersianFrontend, MARKS, save_json
from synthesize import phonemize_for_delivery, utterances

DELIVERY_MARKS = re.compile(r"[?,;:!…]")


def assess_case(frontend, case, register):
    planned = utterances(SimpleNamespace(text=case["text"], dialogue=None, style="auto", intensity=.8))
    ipa = " ".join(phonemize_for_delivery(frontend, text, preserve_pauses=True, register=register)["ipa"]
                   for text, _, _ in planned)
    references = [case["reference_ipa"], *case.get("acceptable_ipa", [])]
    observed = [phone for phone in ipa if phone not in MARKS]
    alternatives = [[phone for phone in ref if phone not in MARKS] for ref in references]
    closest = min(alternatives, key=lambda ref: edit_count(ref, observed))
    styles = [style for _, style, _ in planned]
    return {**case, "ipa": ipa, "phone_edits": edit_count(closest, observed), "reference_phones": len(closest),
            "punctuation_match": any(DELIVERY_MARKS.findall(ipa) == DELIVERY_MARKS.findall(ref) for ref in references),
            "target_pass": bool(re.search(case["expect"], ipa)) if "expect" in case else None,
            "observed_styles": styles, "style_match": styles == case["styles"] if "styles" in case else None}


def run(args):
    torch.set_num_threads(4)
    cases = [case for path in args.cases for case in json.loads(path.read_text(encoding="utf-8"))]
    frontend = PersianFrontend(args.assets, "cpu")
    records = []
    for case in cases:
        try:
            records.append(assess_case(frontend, case, args.register))
        except ValueError as error:
            records.append({**case, "error": str(error)})

    summary = {}
    for split in sorted({case.get("split", "context") for case in cases}):
        rows = [row for row in records if row.get("split", "context") == split]
        valid = [row for row in rows if "error" not in row]
        summary[split] = dict(
            cases=len(rows), errors=len(rows) - len(valid),
            full_phone_matches=sum(row["phone_edits"] == 0 for row in valid),
            phone_edits=sum(row["phone_edits"] for row in valid),
            reference_phones=sum(row["reference_phones"] for row in valid),
            punctuation_matches=sum(row["punctuation_match"] for row in valid),
            style_matches=sum(row["style_match"] is True for row in valid),
            styles_assessed=sum("styles" in row for row in rows),
        )
    save_json(args.out, {"summary": summary, "records": records})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--register", choices=("verbatim", "colloquial", "colloquial-clear"), default="colloquial")
    run(parser.parse_args())
