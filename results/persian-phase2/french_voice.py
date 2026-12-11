"""Run the SIWIS Piper graph with per-request noise and persistent CPU sessions."""

import ctypes
from hashlib import sha256
import os
import re
import struct
from unicodedata import normalize

import numpy as np
import onnx


DURATION_NOISE = "/dp/RandomNormalLike_output_0"
WAVE_NOISE = "/RandomNormalLike_output_0"
# Aligned mean and deviation, the length mask, and the original wave-noise scale.
ACOUSTIC_INPUTS = ("/Transpose_3_output_0", "/Exp_1_output_0", "/Cast_2_output_0", "/Gather_output_0")
WAVE_NOISE_SCALE = 0.667
DURATION_NOISE_SCALE = 0.8
CLAUSE_END = 0x80000
CLAUSE_PUNCTUATION = {
    0x80028: ".", 0x82028: "?", 0x8302D: "!", 0x41014: ", ", 0x4001E: ": ", 0x4101E: "; ",
}
LANGUAGE_SWITCH = re.compile(r"\([^)]*\)")


def split_vits(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    values = {value.name: value for value in model.graph.value_info}
    random_nodes = {node.output[0]: node for node in model.graph.node if node.op_type.startswith("Random")}
    if set(random_nodes) != {DURATION_NOISE, WAVE_NOISE} or any(
            node.op_type != "RandomNormalLike" or tuple(attr.name for attr in node.attribute) != ("dtype",)
            for node in random_nodes.values()):
        raise ValueError("unexpected random inputs in the French voice model")
    for name, node in random_nodes.items():
        model.graph.input.append(values[name])
        model.graph.node.remove(node)
    extract = onnx.utils.Extractor(model)
    encoder = extract.extract_model(["input", "input_lengths", "scales", DURATION_NOISE], list(ACOUSTIC_INPUTS))
    decoder = extract.extract_model([*ACOUSTIC_INPUTS, WAVE_NOISE], ["output"])
    for graph in (encoder, decoder):
        onnx.checker.check_model(graph)
    sample_rate = int(next(prop.value for prop in model.metadata_props if prop.key == "sample_rate"))
    return encoder, decoder, sample_rate


class FrenchPhonemes:
    def __init__(self, tokens, data):
        self.tokens = {}
        for line in tokens.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields:
                self.tokens[fields[0] if len(fields) == 2 else " "] = int(fields[-1])
        lib = ctypes.CDLL("libespeak-ng.so.1")
        lib.espeak_Initialize.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
        lib.espeak_SetVoiceByName.argtypes = (ctypes.c_char_p,)
        lib.espeak_TextToPhonemesWithTerminator.argtypes = (
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        )
        lib.espeak_TextToPhonemesWithTerminator.restype = ctypes.c_char_p
        if lib.espeak_Initialize(2, 0, os.fsencode(data.parent), 0) <= 0 or lib.espeak_SetVoiceByName(b"fr") != 0:
            raise ValueError("cannot initialize French eSpeak phonemization")
        self.lib = lib

    def ids(self, text):
        raw = ctypes.create_string_buffer(text.encode("utf-8"))
        position = ctypes.cast(raw, ctypes.c_void_p)
        terminator = ctypes.c_int()
        sentence = []
        while position:
            phonemes = self.lib.espeak_TextToPhonemesWithTerminator(ctypes.byref(position), 1, 2,
                                                                   ctypes.byref(terminator))
            sentence.extend(LANGUAGE_SWITCH.sub("", normalize("NFD", phonemes.decode("utf-8"))))
            sentence.extend(CLAUSE_PUNCTUATION.get(terminator.value & 0xFFFFF, ""))
            if sentence and (terminator.value & CLAUSE_END or not position):
                pad = self.tokens["_"]
                ids = [self.tokens["^"], pad]
                for char in sentence:
                    if char in self.tokens:
                        ids.extend((self.tokens[char], pad))
                yield ids + [self.tokens["$"]]
                sentence.clear()


def shorten_silence(samples, rate):
    # Match the existing Piper settings for quiet intervals of at least 0.2 s.
    quiet = np.abs(samples) <= .01
    boundaries = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    threshold = int(rate * .2)
    pieces, start = [], 0
    for left, right in boundaries.reshape(-1, 2):
        span = right - left
        if span >= threshold and (right < len(samples) or span > threshold):
            pieces.append(samples[start:left + int(np.float32(span) * np.float32(.2))])
            start = right
    return np.concatenate([*pieces, samples[start:]]) if pieces else samples


class FrenchVoice:
    def __init__(self, path, tokens, data):
        # This worker performs local inference and requires no runtime telemetry.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnxruntime as ort

        encoder, decoder, self.sample_rate = split_vits(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 2
        provider = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(encoder.SerializeToString(), options, providers=provider)
        self.decoder = ort.InferenceSession(decoder.SerializeToString(), options, providers=provider)
        self.phonemes = FrenchPhonemes(tokens, data)

    def generate(self, text, speed, *, seed=None):
        sentences = list(self.phonemes.ids(text))
        if not sentences:
            raise ValueError("empty French phoneme sequence")
        if seed is None:
            fingerprint = sha256(struct.pack("!f", speed))
            for ids in sentences:
                fingerprint.update(struct.pack("!I", len(ids)))
                fingerprint.update(np.asarray(ids, dtype=">i8").tobytes())
            seed = int.from_bytes(fingerprint.digest()[:16], "big")
        rng = np.random.Generator(np.random.PCG64(seed))
        length_scale = 1. / float(np.float32(speed))
        scales = np.asarray((WAVE_NOISE_SCALE, length_scale, DURATION_NOISE_SCALE), dtype=np.float32)
        pieces = []
        for ids in sentences:
            tensors = self.encoder.run(None, {
                "input": np.asarray([ids], dtype=np.int64), "input_lengths": np.asarray([len(ids)], dtype=np.int64),
                "scales": scales, DURATION_NOISE: rng.standard_normal((1, 2, len(ids)), dtype=np.float32),
            })
            noise = rng.standard_normal(tensors[0].shape, dtype=np.float32)
            samples, = self.decoder.run(None, {**dict(zip(ACOUSTIC_INPUTS, tensors, strict=True)), WAVE_NOISE: noise})
            pieces.append(shorten_silence(samples.ravel(), self.sample_rate))
        return np.concatenate(pieces)
