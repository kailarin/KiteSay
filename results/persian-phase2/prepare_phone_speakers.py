"""Extract additional speakers from the pinned Neyshekar V6 training shard."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import wave

import numpy as np
import pyarrow.parquet as pq


def prepare(folder, out):
    meta = json.loads((folder / "sources.json").read_text())
    entry, = [e for e in meta["files"] if e["source_split"] == "train"]
    path = folder / "raw" / Path(entry["file"]).name
    if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("training shard changed")
    data = pq.read_table(path)
    if len(data) != entry["rows"] or len(set(data["id"].to_pylist())) != len(data):
        raise ValueError("training row mismatch")
    rows, rejected, seen = [], [], set()
    out.mkdir(parents=True, exist_ok=False)
    for item in data.to_pylist():
        audio = item["audio"]["bytes"]
        with wave.open(BytesIO(audio)) as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError("expected mono PCM16 at 16 kHz")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float)/32768
        duration = len(pcm)/16000
        key = re.sub(r'[^آ-ی]', '', item["text"])
        sig = sha256(audio).hexdigest()
        reason = None
        if not item["speaker_id"] or len(key) < 5 or re.search('[a-zA-Z0-9۰-۹]', item["text"]):
            reason = "metadata"
        elif not 1 <= duration <= 9 or abs(duration-item["duration"]) > .05:
            reason = "length"
        elif np.mean(abs(pcm) >= .999) > .001 or np.std(pcm) < .001:
            reason = "quiet_or_clipped"
        elif key in seen or sig in seen:
            reason = "duplicate"
        if reason:
            rejected.append([item["id"], reason])
            continue
        seen.update([key, sig])
        name = f'{len(rows):04}.wav'
        (out/name).write_bytes(audio)
        speaker = sha256(item["speaker_id"].encode()).hexdigest()[:16]
        rows.append(dict(wav=name, id=item["id"], speaker=speaker, text=item["text"],
                         seconds=duration, sha256=sig))
    print(len(rows), len({r["speaker"] for r in rows}), Counter(v for _, v in rejected))
    (out/"speakers.json").write_text(json.dumps(dict(rows=rows, rejected=rejected, shard=entry["sha256"],
        source=meta["source"], release=meta["release"], license=meta["license"]), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(**vars(parser.parse_args()))
