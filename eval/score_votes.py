"""Tabulate a completed local ballot, with ties and uncertainty in the denominator."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def pack_id(key):
    payload = json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def score(key, ballot):
    positions = {r["number"]: r["candidate"] for r in key}
    if not key or len(positions) != len(key) or set(positions.values()) - {"A", "B"}:
        raise ValueError("invalid answer key")
    if not isinstance(ballot, dict) or ballot.get("pack_id") != pack_id(key):
        raise ValueError("ballot does not identify this listening pack")
    votes = ballot.get("votes")
    if not isinstance(votes, list):
        raise ValueError("expected a list of responses")
    if len(votes) != len(key) or {r["number"] for r in votes} != positions.keys():
        raise ValueError("expected one response per item")
    totals = Counter(candidate=0, baseline=0, tie=0, unsure=0)
    for vote in votes:
        slot = vote["choice"]
        if slot in ("A", "B"):
            totals["candidate" if positions[vote["number"]] == slot else "baseline"] += 1
        elif slot in ("tie", "unsure"):
            totals[slot] += 1
        else:
            raise ValueError(f"missing or invalid response for {vote['number']}")
    return {**totals, "share": totals["candidate"]/len(key)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("votes", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.key.read_text()), json.loads(args.votes.read_text()))))
