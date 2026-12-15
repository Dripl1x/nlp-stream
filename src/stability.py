import os
from pathlib import Path

import ctranslate2
import numpy as np
import sentencepiece

Root = Path(__file__).resolve().parent
Marks = ".,!?:;…—- "


def Clean(Word):
    return Word.strip(Marks).lower()


class Quick:
    def __init__(self, Device = "cpu", Threads = 2, Name = "quick"):
        Folder = Root / "models" / Name
        self.Tag = []
        SourceFile = "src.spm.model"
        TargetFile = "tgt.spm.model"
        if Name in ["large", "precise"]:
            self.Tag = [">>rus<<"]
            SourceFile = "source.spm"
            TargetFile = "target.spm"
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Folder / SourceFile))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Folder / TargetFile))
        Precision = "int8"
        if Device == "cuda":
            import torch
            Library = Path(torch.__file__).parent / "lib"
            self.Handle = os.add_dll_directory(str(Library))
            os.environ["PATH"] = str(Library) + os.pathsep + os.environ["PATH"]
            Precision = "float16"
        self.Model = ctranslate2.Translator(str(Folder), device = Device, compute_type = Precision,
                                           intra_threads = Threads, inter_threads = 1)

    def Batch(self, Pairs, Final = False, Beam = 4):
        Sources = []
        Prefixes = []
        for Text, Published in Pairs:
            Sources.append(self.Tag + self.Source.encode(Text, out_type = str) + ["</s>"])
            Prefixes.append(self.Target.encode(Published, out_type = str))
        Limit = max(2 * max(map(len, Sources)) + 12, max(map(len, Prefixes)) + 10)
        Number = 3
        if Final:
            Number = 1
        Output = self.Model.translate_batch(Sources, target_prefix = Prefixes, beam_size = Beam,
                                            num_hypotheses = Number, disable_unk = True,
                                            max_decoding_length = Limit, no_repeat_ngram_size = 5,
                                            return_scores = not Final, return_attention = not Final)
        Answers = []
        for Pair, Source, Prefix, Part in zip(Pairs, Sources, Prefixes, Output):
            Start = len(Prefix)
            if Part.hypotheses[0][:Start] != Prefix:
                raise ValueError("Изменился опубликованный текст")
            Tails = [Tokens[Start:] for Tokens in Part.hypotheses]
            Options = [self.Target.decode(Tokens).split() for Tokens in Tails]
            Features = []
            if not Final and Options[0]:
                Features = Describe(Pair[0], Source, Tails[0], Options, Part.scores, Part.attention[0][Start:])
            Answers.append((Options, Features))
        return Answers


def Describe(Text, Source, Tokens, Options, Scores, Attention):
    Locations = [Index for Index, Token in enumerate(Source) if Token.startswith("▁")]
    while len(Locations) < 3:
        Locations.insert(0, 0)
    Begins = [0]
    for Index in range(1, len(Tokens)):
        if Tokens[Index].startswith("▁") and Tokens[Index - 1] != "▁":
            Begins.append(Index)
    Words = Options[0]
    while len(Begins) < len(Words):
        Begins.append(len(Tokens) - 1)
    Begins.append(len(Tokens))
    Tail = Text.split()[-1]
    Rows = []
    Matrix = np.array(Attention, dtype = np.float32)
    for Index, Word in enumerate(Words):
        Left = Begins[Index]
        Right = max(Left + 1, Begins[Index + 1])
        Mass = Matrix[Left:Right].mean(axis = 0)
        Distance = len(Words) - Index - 1
        Items = [min(6, Distance), min(10, len(Tokens) - Right), min(6, Index + len(Text.split()) - len(Words)),
                 min(10, len(Word)), min(6, Right - Left), Word[-1] in Marks, Word[0].isupper(),
                 any(Letter.isdigit() for Letter in Word), min(10, len(Tail)), Tail[-1] in Marks,
                 min(12, len(Text.split())), len(Source) - Locations[-1] - 1, Tail[0].isupper(),
                 Mass[-1], Mass[Locations[-1]:-1].sum(), Mass[Locations[-2]:-1].sum(),
                 Mass[Locations[-3]:-1].sum(), Mass.max(), min(10, len(Source) - 1 - int(Mass.argmax()))]
        for Rank in [1, 2]:
            Alternative = Options[Rank]
            Equal = False
            if Index < len(Alternative):
                Equal = Clean(Alternative[Index]) == Clean(Word)
            Items.extend([Equal, Scores[0] - Scores[Rank]])
        Rows.append([float(Value) for Value in Items])
    return Rows


class Predictor:
    def __init__(self, File):
        self.Weights = dict(np.load(File))

    def Predict(self, Features):
        Values = self.Weights
        X = (np.asarray(Features, dtype = np.float32) - Values["Mean"]) / Values["Scale"]
        for Layer in ["0", "2", "4"]:
            X = X @ Values[Layer + ".weight"].T + Values[Layer + ".bias"]
            Probability = 1 / (1 + np.exp(-np.clip(X, -60, 60)))
            X = X * Probability
        return Probability[:, 0]
