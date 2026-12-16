"""Word-level features and the two stability classifiers."""

import hashlib
import json
from pathlib import Path

import numpy as np

Root = Path(__file__).resolve().parents[1]
Marks = ".,!?:;…—- "


def Clean(Word):
    return Word.strip(Marks).lower()


def Read(File):
    return json.loads(File.read_text(encoding = "utf-8"))


def Hash(Record):
    Text = json.dumps(Record, sort_keys = True, ensure_ascii = False).encode("utf-8")
    return hashlib.sha256(Text).hexdigest()


def Save(File, Record):
    File.parent.mkdir(parents=True, exist_ok=True)
    File.write_text(json.dumps(Record, ensure_ascii=False, indent=2), encoding="utf-8")


def Load(Split):
    with np.load(Root / "data" / "features.npz", allow_pickle=False) as Data:
        return tuple(Data[f"{Split}_{Field}"] for Field in ("X", "Y", "keys"))


def Common(A, B):
    for Index, (X, Y) in enumerate(zip(A, B)):
        if X != Y:
            return Index
    return min(len(A), len(B))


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
        self.Weights = dict(np.load(File, allow_pickle=False))

    def Predict(self, Features):
        Values = self.Weights
        X = (np.asarray(Features, dtype = np.float32) - Values["Mean"]) / Values["Scale"]
        for Layer in ["0", "2", "4"]:
            X = X @ Values[Layer + ".weight"].T + Values[Layer + ".bias"]
            Probability = 1 / (1 + np.exp(-np.clip(X, -60, 60)))
            X = X * Probability
        return Probability[:, 0]


Fields = ["RightWords", "RightPieces", "Offset", "Letters", "Pieces", "Punctuation", "Upper", "Digits",
          "SourceTail", "SourcePunctuation", "SourceLength", "LastPieces", "SourceUpper",
          "EndMass", "LastMass", "TwoMass", "ThreeMass", "TopMass", "TopDistance",
          "Second", "SecondGap", "Third", "ThirdGap",
          "Position", "TailLength", "FixedLength", "EnglishAhead", "EnglishAdded", "EnglishLost",
          "EnglishPreserved", "RawChange", "Truncated", "Elapsed", "Wait", "SinceCommit",
          "Repeated", "RepeatedTwice", "RepeatedWords", "KeptAfter", "EnglishStable", "SharedRight",
          "Vote", "ExactVote", "PrefixVote", "ExactPrefix", "LettersRight", "AtEnd", "SourceNumber",
          "AfterComma", "SourceFunction", "BeforeName", "CapitalTail", "Content", "ShortTail"]


def Lower(Text):
    return [Clean(Word) for Word in Text.split()]


def Head(Words):
    return [Clean(Word) for Word in Words]


class Memory:
    def __init__(self):
        self.Previous = []
        self.Before = []
        self.English = []
        self.Raw = []
        self.Time = 0
        self.Last = 0

    def Features(self, Answer, Raw, Prefix, Moment):
        Options, Base = Answer.Pick()
        Words = Options[0]
        Original = Answer.Text.split()
        English = Lower(Answer.Text)
        Heard = Lower(Raw)
        Fixed = Lower(Prefix)
        Begin = len(Fixed)
        Current = Fixed + Head(Words)
        Shared = Common(Current, self.Previous)
        Twice = min(Shared, Common(Current, self.Before))
        Same = Common(English, self.English)
        Changed = len(self.Raw) - Common(Heard, self.Raw)
        Repeat = Common(self.Previous[Begin:], Current[Begin:])
        if self.Previous[:Begin] != Fixed:
            Repeat = 0
        CleanOptions = [Head(Choice) for Choice in Answer.Options]
        Full = [Common(Choice, Current[Begin:]) for Choice in CleanOptions]
        Exact = [Common(Choice, Words) for Choice in Answer.Options]
        Tail = Original[-1]
        Function = English[-1] in ("a", "an", "the", "of", "for", "at", "by", "to", "in", "on",
                                   "was", "is", "are", "with", "and", "or", "that", "as", "from", "not")
        Rows = []
        for Index, (Word, Vector) in enumerate(zip(Words, Base)):
            Position = Begin + Index
            Vote = 0
            RawVote = 0
            for Option in Answer.Options:
                if Index < len(Option):
                    Vote += int(Clean(Option[Index]) == Current[Position])
                    RawVote += int(Option[Index] == Word)
            N = len(Answer.Options)
            Extra = [min(8, Position), min(10, len(Words)), min(12, Begin),
                     min(8, max(-5, len(English) - Position)), min(5, len(English) - Same),
                     min(5, len(self.English) - Same), min(8, Same), min(5, Changed),
                     len(Heard) > len(English), min(8, Moment / 16000),
                     min(2, (Moment - self.Time) / 16000), min(3, (Moment - self.Last) / 16000),
                     Shared > Position, Twice > Position, min(5, Repeat),
                     min(5, max(0, Shared - Position - 1)), Same == len(self.English) and Same > 0,
                     min(5, max(-5, Shared - Position)), Vote / N, RawVote / N,
                     sum(C > Index for C in Full) / N, sum(C > Index for C in Exact) / N,
                     min(22, sum(map(len, Words[Index + 1:]))), Index + 1 == len(Words),
                     any(C.isdigit() for C in Tail), "," in Tail or Raw.endswith(","), Function,
                     Word[:1].isupper() and Position > 0, Tail.istitle(), bool(Clean(Word)), len(Tail) < 3]
            Rows.append(Vector + [float(Value) for Value in Extra])
        self.English = English
        self.Raw = Heard
        self.Before = self.Previous
        self.Previous = Current
        self.Time = Moment
        if Rows and len(Rows[0]) != len(Fields):
            raise ValueError(len(Rows[0]))
        return Words, Rows


class Risk:
    def __init__(self, File):
        self.Values = dict(np.load(File, allow_pickle = False))
        if self.Values["fields"].tolist() != Fields:
            raise ValueError("The feature order differs from the training data")

    def Predict(self, Rows):
        X = np.asarray(Rows, dtype = np.float32)
        X = (X - self.Values["mean"]) / self.Values["scale"]
        X = np.clip(X, -6, 6)
        for Layer in ["0", "2", "4"]:
            W = self.Values[Layer + ".weight"]
            B = self.Values[Layer + ".bias"]
            X = X @ W.swapaxes(-1, -2) + B[..., None, :]
            P = 1 / (1 + np.exp(-np.clip(X, -50, 50)))
            X = X * P
        if P.ndim == 3:
            return P.mean(axis = 0)
        return P
