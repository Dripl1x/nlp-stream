import os
from pathlib import Path

import ctranslate2
import sentencepiece

from consensus import Decoder
from history import Fields, Reader, Risk
from instant import Instant, Words as Tokens
from merge_adapter import Data
from publish import ModelWeights, Predictor
from stability import Root

File = Root / "models" / "gate-speech" / "risk.npz"
Repeated = Fields.index("Repeated")
Ahead = Fields.index("EnglishAhead")
Changed = Fields.index("EnglishLost")
PrefixVote = Fields.index("PrefixVote")
Name = Fields.index("BeforeName")
Last = Fields.index("AtEnd")
Silent = Fields.index("SinceCommit")
Twice = Fields.index("RepeatedTwice")

# На первых шагах перевод остаётся предварительным.
Minimum = {"delay129": 20640, "delay161": 25760, "delay193": 30880, "delay225": 36000}


Routes = {"start100": "short", "intro100": "first", "finish100": "unfinished"}


def TranslationModels(Name):
    if Name in Routes:
        return ["full100", "mixed100"]
    return [Name]


def FirstModel(Rule, Source, Prefix, Final):
    if Final:
        return False
    if Rule == "short":
        return len(Source.split()) <= 6
    if Rule == "first":
        return len(Prefix.split()) < 3
    return Rule == "unfinished"


class Translate(Decoder):
    def __init__(self, Name, Beam = 8, Device = "cuda"):
        Models = TranslationModels(Name)
        self.Rule = Routes.get(Name)
        self.Early = Translate(Models[1], Beam, Device) if self.Rule else None
        Folder = Data(Models[0])
        Precision = "int8"
        if Device == "cuda":
            import torch
            Library = Path(torch.__file__).parent / "lib"
            self.Handle = os.add_dll_directory(str(Library))
            os.environ["PATH"] = str(Library) + os.pathsep + os.environ["PATH"]
            Precision = "float16"
        self.Tag = [">>rus<<"]
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "source.spm"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "target.spm"))
        self.Model = ctranslate2.Translator(str(Folder), device = Device, compute_type = Precision,
                                           intra_threads = 2, inter_threads = 1)
        self.Beam = Beam

    def Batch(self, Pairs, Final = False):
        if not self.Rule or Final:
            return super().Batch(Pairs, Final)
        Groups = {True: [], False: []}
        for I, (Source, Prefix) in enumerate(Pairs):
            Begin = FirstModel(self.Rule, Source, Prefix, Final)
            Groups[Begin].append(I)
        Output = [None] * len(Pairs)
        for Begin, Indices in Groups.items():
            if not Indices:
                continue
            TranslatePart = self.Early.Batch if Begin else super().Batch
            Answers = TranslatePart([Pairs[I] for I in Indices], Final)
            for I, Answer in zip(Indices, Answers, strict = True):
                Output[I] = Answer
        return Output


class Safe(Reader):
    def __init__(self, Gate, Level, Style = "mix", Input = "strip"):
        super().__init__(f"both-{Input}-103")
        self.Gate = Gate
        self.Level = Level
        self.Style = Style.removeprefix("burst").removeprefix("limited")
        self.Burst = Style.startswith("burst")
        if self.Burst:
            self.Fixed.Next = 12960
            self.Fixed.Step = 2560

    def Read(self, Moment, Source, Final):
        if self.Burst and not Final and Moment <= 10400 and not self.Prefix:
            Start = " ".join(Tokens(Source))
            if Start in ("yeah", "okay", "ok", "uh", "mm", "mm hmm", "um", "hmm"):
                return False
        return super().Read(Moment, Source, Final)

    def Select(self, Words, Rows, Moment):
        if not Rows:
            return 0, []
        Prefix, Word, Reference = self.Gate.Predict(Rows).T
        Confidence = 0.63 * Prefix + 0.37 * Word
        if self.Style == "wait":
            K = round(100 * self.Level)
            Target = len(self.Source.split()) - K + 1
            Keep = min(len(Words), max(0, Target - len(self.Prefix.split())))
            return Keep, [round(float(Value), 4) for Value in Confidence]
        if self.Style == "local":
            Keep = 0
            for Features in Rows:
                if not Features[Repeated]:
                    break
                Keep += 1
            return Keep, [round(float(Value), 4) for Value in Confidence]
        Scores = 0.40 * Prefix + 0.50 * Word + 0.10 * Reference
        Rule = self.Style
        if Rule in Minimum:
            if Moment < Minimum[Rule]:
                return 0, [round(float(Value), 4) for Value in Confidence]
            Rule = "confirm"
        if Rule in ("confirm", "bridge", "repeat"):
            Keep = 0
            Gain = 0
            Best = 0
            for I, Items in enumerate(Rows):
                Reused = bool(Items[Repeated])
                Cost = self.Level
                if not Reused:
                    if Rule == "confirm":
                        break
                    if Rule == "bridge":
                        if Items[Changed] or Items[Last] or Items[Ahead] < 2:
                            break
                        if Items[PrefixVote] < 0.75 or Items[Name] or any(C.isdigit() for C in Words[I]):
                            break
                    Cost = max(0.84, Cost + 0.19)
                if Rule != "confirm" and Items[Twice]:
                    Cost -= 0.12
                Gain += float(Scores[I]) - Cost
                if Gain > Best:
                    Keep = I + 1
                    Best = Gain
            return Keep, [round(float(Value), 4) for Value in Confidence]
        if self.Style == "strict":
            Scores = Prefix
        if self.Style == "word":
            Scores = Word
        if self.Style == "aligned":
            Scores = 0.80 * Word + 0.20 * Reference
        Keep = max(0, len(Words) - 8)
        Best = 0
        Gain = 0
        for I in range(Keep, len(Words)):
            Cost = self.Level
            if self.Style == "vote" and Rows[I][Repeated]:
                Cost -= 0.10
            if self.Style == "care":
                Digit = any(Char.isdigit() for Char in Words[I])
                if Digit and Rows[I][Last] and not Rows[I][Repeated]:
                    break
                if Rows[I][Repeated]:
                    Cost -= 0.06
                else:
                    if Digit or Rows[I][Name]:
                        Cost += 0.07
                    if Rows[I][Changed]:
                        Cost += 0.04
            if self.Style == "agree":
                Cost += 0.10 * (0.75 - Rows[I][PrefixVote])
                if Rows[I][Repeated]:
                    Cost -= 0.05
            if self.Style == "pace":
                Wait = min(1.0, max(0.0, (Rows[I][Silent] - 0.48) / 1.12))
                Context = min(1.0, max(0.0, Rows[I][Ahead] / 4))
                Cost -= 0.16 * Wait * Context
                if Rows[I][Twice]:
                    Cost -= 0.06
                if not Rows[I][Repeated]:
                    if Rows[I][Last]:
                        Cost += 0.06
                    if Rows[I][Changed] and Rows[I][Ahead] <= 2:
                        Cost += 0.04
            if self.Style == "early":
                Cost -= 0.07 * min(1.0, Moment / 24000)
                if Rows[I][Ahead] <= 1:
                    Cost += 0.04
            Gain += float(Scores[I]) - Cost
            if Gain > Best:
                Keep = I + 1
                Best = Gain
        return Keep, [round(float(Value), 4) for Value in Confidence]


def State(Mode, Weights):
    if Mode == "legacy":
        return Instant("both-strip-103", Weights)
    if Mode == "offline":
        return Instant("both-end-0", Weights)
    Style, Input, Level = Mode.split("-")
    return Safe(Weights, int(Level) / 100, Style, Input)


def Weights(Mode):
    if Mode in ("legacy", "offline"):
        return Predictor(ModelWeights("opus"))
    if Mode.removeprefix("burst").startswith("limited"):
        return Risk(File.with_name("limited.npz"))
    return Risk(File)
