"""Train a local phone classifier on aligned, article-disjoint recordings."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn

from audio_io import read_audio
from prepare import AcousticAligner, ROOT, SR, save_json, tokenize_phones
from train import digest, save_weights

SHORT = 'æeo'
VOWELS = SHORT + 'ɒiu'
LAYERS = (12, 18)
SYMBOLS = VOWELS + 'bdfhjklmnpstvxzɡɣɾʃʒʔʧʤ'


def features(result):
    return torch.cat([result.hidden_states[i] for i in LAYERS], dim=-1).float()


def classifier(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(SYMBOLS)))


def load_probe(path, base, device, *, split=None):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if split is not None and split != data['split']:
        raise ValueError('validation split differs from training manifest')
    if (data['symbols'] != SYMBOLS or data['layers'] != LAYERS or
            data['encoder'] != digest(base/'pytorch_model.bin')):
        raise ValueError('phone classifier does not match the acoustic encoder')
    model = classifier(data['width'])
    model.load_state_dict(data['state'])
    return model.to(device).eval().requires_grad_(False)


def recordings(folder):
    evidence = folder/'evidence.json'
    split = json.loads((folder/'pairs/split.json').read_text())
    if split['waveform'] != 'recording' or split['evidence'] != digest(evidence):
        raise ValueError('recording evidence mismatch')
    source = {r['id']: r for r in json.loads(evidence.read_text())['rows']}
    rows = []
    for row in split['rows']:
        r = source[row['id']]
        if any(row[k] != r[k] for k in ('article', 'text', 'ipa', 'sha256', 'split')):
            raise ValueError('pair manifest mismatch')
        rows.append(r)
    if {r['split'] for r in rows} != {'train', 'valid'}:
        raise ValueError('requires training and held-out data')
    for key in ('article', 'text', 'sha256', 'id'):
        if set.intersection(*({r[key] for r in rows if r['split']==s} for s in ('train','valid'))):
            raise ValueError(f'overlapping {key}')
    return sorted(rows, key=lambda r:r['seconds'])


@torch.no_grad()
def extract(rows, aligner):
    examples = []
    for start in range(0, len(rows), 8):
        signals = []
        batch = rows[start:start+8]
        for r in batch:
            path = ROOT/r['wav']
            if digest(path) != r['sha256']:
                raise ValueError(r['id'])
            audio = read_audio(path, SR)
            if abs(len(audio)/SR - r['seconds']) > .05 or np.max(np.abs(audio)) > 1:
                raise ValueError('invalid audio length or range')
            signals.append(resample_poly(audio, 2, 3))
        feed = aligner.feature(signals, sampling_rate=16000, padding=True,
                               return_attention_mask=True, return_tensors='pt').to(aligner.device)
        result = aligner.model(**feed, output_hidden_states=True)
        vectors = features(result)
        for i, r in enumerate(batch):
            tokens, positions, _ = tokenize_phones(r['ipa'], aligner.vocab)
            if positions != r['positions'] or len(tokens) != len(r['hits']):
                raise ValueError('invalid phone positions')
            ids = [round(np.mean(h)) for h in r['hits']]
            labels = [SYMBOLS.index(r['ipa'][j-1]) for j in positions]
            examples.append((vectors[i, ids].half().cpu(), result.logits[i, ids].float().cpu(),
                             torch.tensor(labels), r['split']=='valid'))
        if start % 400 == 0:
            print(start, flush=True)
    return examples


def metrics(y, pred):
    scores = {}
    for symbols in (SHORT, VOWELS, SYMBOLS, *SHORT):
        mask = torch.isin(y, torch.tensor([SYMBOLS.index(s) for s in symbols]))
        scores[symbols] = dict(count=int(mask.sum()), correct=int((pred[mask]==y[mask]).sum()),
                               accuracy=float((pred[mask]==y[mask]).float().mean()))
    return scores


def train(folder, assets, out, device):
    torch.manual_seed(6742)
    torch.set_num_threads(4)
    rows = recordings(folder)
    out.mkdir(parents=True, exist_ok=False)
    encoder = AcousticAligner(assets/'align', device)
    data = extract(rows, encoder)
    def subset(valid):
        return [torch.cat([r[k] for r in data if r[-1]==valid]) for k in range(3)]
    x, _, y = subset(False)
    test, logits, labels = subset(True)
    x, y = x.float().to(device), y.to(device)
    net = classifier(x.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for _ in range(12):
        for ids in torch.randperm(len(x), device=device).split(1024):
            loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
            if not torch.isfinite(loss):
                raise ValueError('invalid phone loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
    save_weights(out/'probe.pt', dict(width=x.shape[1], symbols=SYMBOLS, layers=LAYERS,
                                      state=net.cpu().state_dict(), encoder=digest(assets/'align/pytorch_model.bin'),
                                      split=digest(folder/'pairs/split.json')))
    net = load_probe(out/'probe.pt', assets/'align', 'cpu')
    pred = net(test.float()).argmax(1)
    ids = [tokenize_phones(s, encoder.vocab)[0][0] for s in SYMBOLS]
    scores = dict(split=digest(folder/'pairs/split.json'), counts=dict(Counter(r['split'] for r in rows)),
                  base=metrics(labels, logits[:, ids].argmax(1)), probe=metrics(labels,pred))
    save_json(out/'scores.json', scores)
    print(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder','assets','out'):
        parser.add_argument('--'+arg, required=True, type=Path)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    train(**vars(parser.parse_args()))
