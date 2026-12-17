import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asr_scoring import clean, edit_count
from audio_io import read_audio, write_wav
from prepare import OUT, PHASE1, ROOT, SR, save_json
from train import ACOUSTIC, DURATION, load_base, load_delta, render


ASR_RATE = 16000
ASR_RESAMPLE = (2, 3)
ASR_DEFAULT_TOKENS = 96
WHISPER_CPP_THREADS = 4
WHISPER_CPP_FLAGS = ("-nt", "-otxt", "-nf", "-mc", "0")
WHISPER_CPP_TIMEOUT = 180
WHISPER_CPP_LANGUAGES = {"persian": "fa", "english": "en", None: "auto"}


class Recognizer:
    def __init__(self, path, device, *, beams=1):
        self.processor = WhisperProcessor.from_pretrained(path,local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True).eval().to(device)
        if torch.device(device).type == "cpu":
            self.model.float()
        self.device = device
        self.beams = beams

    @torch.inference_mode()
    def __call__(self, audio, *, max_new_tokens=ASR_DEFAULT_TOKENS, language="persian"):
        signal = resample_poly(audio, *ASR_RESAMPLE)
        feed = self.processor.feature_extractor(signal,sampling_rate=ASR_RATE,
                                                return_attention_mask=True,return_tensors="pt").to(
                                                    device=self.device, dtype=self.model.dtype)
        ids = self.model.generate(**feed, language=language, task="transcribe",
                                  do_sample=False, max_new_tokens=max_new_tokens, num_beams=self.beams)
        return self.processor.batch_decode(ids,skip_special_tokens=True)[0]


class WhisperCppRecognizer:
    def __init__(self, executable, model, device, *, beams=3):
        self.executable = executable.resolve()
        self.model = model.resolve()
        if not self.executable.is_file() or not self.model.is_file():
            raise ValueError("whisper.cpp requires a local executable and model file")
        self.options = ["-ng"] if device == "cpu" else []
        self.beams = beams

    def __call__(self, audio, *, language="persian"):
        locale = WHISPER_CPP_LANGUAGES[language]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "speech.wav"
            sf.write(path, resample_poly(audio, *ASR_RESAMPLE), ASR_RATE, subtype="PCM_16")
            command = [str(self.executable), *self.options, "-t", str(WHISPER_CPP_THREADS), "-m", str(self.model),
                       "-l", locale, *WHISPER_CPP_FLAGS, "-bs", str(self.beams), str(path)]
            try:
                result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                        timeout=WHISPER_CPP_TIMEOUT)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("whisper.cpp decoding timed out") from error
            transcript = path.with_suffix(".wav.txt")
            if result.returncode or not transcript.is_file():
                raise RuntimeError(f"whisper.cpp did not transcribe the clip: {result.stderr[-500:]}")
            return transcript.read_text(encoding="utf-8").strip()


def row_result(recognizer, sample, group, audio, runtime, path):
    predicted = recognizer(audio)
    ref, hyp = clean(sample["text"]), clean(predicted)
    ref_text, hyp_text = ref.replace(" ",""),hyp.replace(" ","")
    return dict(group=group,id=sample["id"],split=sample["split"],article=sample.get("article",""),
                pilot=sample["pilot"],
                text=sample["text"],ipa=sample["ipa"],recognized=predicted,
                chars=len(ref_text),char_edits=edit_count(ref_text,hyp_text),
                words=len(ref.split()),word_edits=edit_count(ref.split(),hyp.split()),
                wav=str(path.relative_to(ROOT)),seconds=len(audio)/SR,
                rms_dbfs=float(20*np.log10(np.sqrt(np.mean(audio.astype(np.float64)**2)))),
                reference_s=sample.get("seconds"),**{k:v for k,v in runtime.items() if k!="seconds"})


def summarize(records, common):
    output = {}
    for group in sorted({row["group"] for row in records}):
        output[group] = {}
        for name, selected in [
            ("all", [row for row in records if row["group"]==group]),
            ("common_five", [row for row in records if row["group"]==group and row["id"] in common]),
            ("articles", [row for row in records if row["group"]==group and row["split"]=="test"]),
            ("pilot_and_novel", [row for row in records if row["group"]==group and (row["pilot"]=="test" or row["split"]=="novel")]),
        ]:
            if not selected:
                continue
            metrics = dict(clips=len(selected),
                           cer=sum(row["char_edits"] for row in selected)/sum(row["chars"] for row in selected),
                           wer=sum(row["word_edits"] for row in selected)/sum(row["words"] for row in selected))
            times = [row["load_free_s"] for row in selected if row.get("load_free_s") is not None]
            if times:
                metrics["median_synthesis_s"] = statistics.median(times)
                metrics["median_rtf"] = statistics.median(row["rtf"] for row in selected)
                metrics["clipped_samples"] = sum(row["clipped_samples"] for row in selected)
            errors = [abs(row["reference_s"]-row["seconds"]) for row in selected if row["reference_s"] is not None]
            if errors:
                metrics["median_abs_duration_error_s"] = statistics.median(errors)
            output[group][name] = metrics
    return output


def main(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    manifest = json.loads((OUT/f"{args.stage}.json").read_text())
    cases = [row for row in manifest if row["split"] in {"test","novel"} and "frontend_error" not in row]
    assert len([row for row in cases if row["pilot"]=="test"]) == 12
    assert len([row for row in cases if row["split"]=="novel"]) == 2
    label = args.label or f"{args.stage}{'-ablation' if args.ablate else ''}"
    folder = OUT/f"evaluation-{label}"
    folder.mkdir(exist_ok=True)
    recognizer = Recognizer(args.assets/"asr",args.device)
    common = {path.stem for path in (PHASE1/"ava").glob("*.wav")}
    records = []
    for row in cases if not args.ablate else []:
        if row["wav"]:
            path = ROOT/row["wav"]
            records.append(row_result(recognizer,row,"reference",read_audio(path, SR),{},path))
        if row["id"] in common:
            path = PHASE1/"ava"/f"{row['id']}.wav"
            records.append(row_result(recognizer,row,"ava",read_audio(path, SR),{},path))
        phase1 = PHASE1/"pytorch-cpu/train-24"/f"{row['id']}.wav"
        if phase1.exists():
            records.append(row_result(recognizer,row,"phase1",read_audio(phase1, SR),{},phase1))
    base = args.assets/"base"
    if args.ablate:
        if len(args.checkpoint) != 1:
            raise ValueError("isolated layer evaluation requires one checkpoint")
        path = args.checkpoint[0]
        groups = [("duration-only",path,DURATION),("acoustic-only",path,ACOUSTIC)]
    else:
        groups = [("base-contextual", None, None)]
        stems = [path.stem for path in args.checkpoint]
        for path in args.checkpoint:
            name = path.stem if stems.count(path.stem) == 1 else f"{path.parent.name}-{path.stem}"
            groups.append((name, path, None))
        names = [name for name, _, _ in groups]
        if len(set(names + ["reference", "ava", "phase1"])) != len(names) + 3:
            raise ValueError("checkpoint labels must be unique and distinct from reference groups")
    for group,path,layers in groups:
        model,voice = load_base(base,args.device)
        if path:
            load_delta(model,path,base/"af_heart.pt",layers)
        directory = folder/group
        directory.mkdir(exist_ok=True)
        for row in cases:
            audio,runtime = render(model,voice,row)
            wav = directory/f"{row['id']}.wav"
            decoded = write_wav(wav, audio, SR)
            records.append(row_result(recognizer,row,group,decoded,runtime,wav))
        del model,voice
        print("evaluated",group,len(cases),flush=True)
    columns = list(dict.fromkeys(key for row in records for key in row))
    with (folder/"recognition.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    results = summarize(records,common)
    save_json(folder/"metrics.json",results)
    print(json.dumps(results,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets",required=True,type=Path)
    parser.add_argument("--stage",choices=("pilot","full"),required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--checkpoint",required=True,type=Path,nargs="+")
    parser.add_argument("--ablate",action="store_true")
    parser.add_argument("--label")
    main(parser.parse_args())
