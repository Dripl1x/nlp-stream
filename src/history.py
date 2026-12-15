import numpy as np

from captions import Format
from instant import Instant
from preview import Common
from stability import Clean, Marks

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
        self.Step = 0

    def Features(self, Answer, Raw, Prefix, Moment, Method = "both"):
        Options, Base = Answer.Pick(Method)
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
        self.Step += 1
        if Rows and len(Rows[0]) != len(Fields):
            raise ValueError(len(Rows[0]))
        return Words, Rows


class Reader(Instant):
    def __init__(self, Setting = "both-strip-103"):
        super().__init__(Setting, None)
        self.Memory = Memory()
        self.Raw = ""
        self.LastText = ""

    def Read(self, Moment, Source, Final):
        self.Raw = Source
        if Final and not Source:
            Source = self.LastText
        if Source:
            self.LastText = Source
        return super().Read(Moment, Source, Final)

    def Select(self, Words, Rows, Moment):
        raise NotImplementedError

    def Commit(self, Moment, Answer, Final):
        Prefix = self.Prefix
        if Final:
            Options, Base = Answer.Pick(self.Fixed.Method)
            Words = Options[0]
            Segment = " ".join(Words)
            Confidence = []
        else:
            Words, Rows = self.Memory.Features(Answer, self.Raw, Prefix, Moment, self.Fixed.Method)
            Count, Confidence = self.Select(Words, Rows, Moment)
            if self.Provisional:
                Count = 0
            Segment = " ".join(Words[:Count]).rstrip(Marks)
        if Segment:
            self.Events.append([Moment, Segment])
            self.Prefix = (Prefix + " " + Segment).strip()
            self.Fixed.Prefix = self.Prefix
            self.Memory.Last = Moment
        Fixed = Format(self.Prefix)
        Text = Fixed
        if not Final:
            Text = Format((Prefix + " " + " ".join(Words)).strip()).rstrip(".!?… ")
            if not Text.startswith(Fixed):
                Text = Fixed
        self.Screen = Text
        self.Steps.append([Moment, Fixed, Text, Confidence])


class Risk:
    def __init__(self, File):
        self.Values = dict(np.load(File, allow_pickle = False))
        if self.Values["fields"].tolist() != Fields:
            raise ValueError("Разные признаки")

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
