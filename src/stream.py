import os
import sys
import time
from pathlib import Path

Root = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(Root / ".cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(Root / ".cache" / "torch")
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

Local = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "LocalTranscriber"
sys.path.insert(0, str(Local))

import engine
import numpy as np
import torch
import gigaam
import ctranslate2
import sentencepiece

Rate = engine.SAMPLE_RATE
Packet = 5120
Modes = ["end", "fixed", "lag", "adaptive"]


def Progress(Stage, Fraction, Details):
    pass


def Audio(File, Stop):
    return engine.decode_audio(Path(File), Progress, Stop)


def Common(First, Second):
    Count = 0
    for A, B in zip(First, Second):
        if A != B:
            break
        Count += 1
    return Count


class Speech(engine.Engine):
    def __init__(self, Device = "cpu"):
        super().__init__("v4_rnnt")
        self.Device = Device
        torch.set_num_threads(3)

    def _load(self):
        Folder = Root / "models" / "speech"
        for Name in ["v4_rnnt.ckpt", "v4_rnnt_e2e_tokenizer.model", "v4_rnnt_raw_tokenizer.model"]:
            if not (Folder / Name).is_file():
                raise FileNotFoundError(Name)
        return gigaam.load_model(self.model_id, device = self.Device,
                                 streaming = True, future_context_ms = 320,
                                 download_root = str(Folder), word_timestamps = True)

    def Reset(self):
        self.load().reset_state()
        self.Text = ""

    def Read(self, Samples, Final):
        Result = self.load().transcribe_partial(torch.from_numpy(Samples), final = Final)
        self.Text += Result["e2e"].text
        return self.Text.strip()


class Translation:
    def __init__(self):
        Folder = Root / "models" / "translation"
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "source.spm"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "target.spm"))
        self.Model = ctranslate2.Translator(str(Folder), device = "cpu", compute_type = "int8",
                                          inter_threads = 1, intra_threads = 3)

    def Run(self, Text, Final = False):
        if not Text:
            return ""
        Tokens = self.Source.encode(Text, out_type = str)
        Tokens.append("</s>")
        Beam = 1
        if Final:
            Beam = 3
        Limit = min(256, len(Tokens) * 2 + 8)
        Result = self.Model.translate_batch([Tokens], beam_size = Beam,
                                            max_decoding_length = Limit,
                                            disable_unk = True)
        return self.Target.decode(Result[0].hypotheses[0]).strip()


class Subtitles:
    def __init__(self, Translator, Mode = "adaptive"):
        self.Translator = Translator
        self.Mode = Mode
        self.Previous = []
        self.Shown = []
        self.LastText = ""
        self.Next = 2.0

    def Update(self, Source, Now, Final):
        Size = len(Source.split())
        if not Source:
            return ""
        if Final:
            return self.Translator.Run(Source, True)
        if self.Mode == "end":
            return ""
        if self.Mode == "fixed":
            if Now < self.Next:
                return " ".join(self.Shown)
            self.Next = 2 * (int(Now / 2) + 1)
        if Source == self.LastText:
            return " ".join(self.Shown)
        if Size < 2:
            return ""
        self.LastText = Source
        Draft = self.Translator.Run(Source).split()
        if self.Mode == "fixed":
            self.Shown = Draft
        if self.Mode == "lag":
            self.Shown = Draft[:max(0, Size - 3)]
        if self.Mode == "adaptive":
            Stable = Common(Draft, self.Previous)
            Candidate = Draft[:Stable]
            if not self.Shown and Size >= 5 and not Candidate:
                Candidate = Draft[:2]
            if len(Candidate) > len(self.Shown):
                self.Shown = Candidate
            self.Previous = Draft
        return " ".join(self.Shown)


def Packets(Samples, Offset = 0):
    Start = 0
    Size = Packet + Offset
    while Start < len(Samples):
        End = min(Start + Size, len(Samples))
        yield Samples[Start:End], End == len(Samples)
        Start = End
        Size = Packet


def FileStream(Samples, Stop, Offset = 0):
    Start = time.perf_counter()
    Count = 0
    for Block, Final in Packets(Samples, Offset):
        Count += len(Block)
        Deadline = Start + Count / Rate
        if Stop.wait(max(0, Deadline - time.perf_counter())):
            return
        yield Block, Final


def TranslateStream(Recognizer, Translator, Blocks, Stop, Mode = "adaptive"):
    Recognizer.Reset()
    Policy = Subtitles(Translator, Mode)
    Count = 0
    for Block, Final in Blocks:
        if Stop.is_set():
            return
        Count += len(Block)
        Source = Recognizer.Read(Block, Final)
        Caption = Policy.Update(Source, Count / Rate, Final)
        yield Source, Caption, Count / Rate, Final
        if Final:
            Count = 0
            Recognizer.Reset()
            Policy = Subtitles(Translator, Mode)
