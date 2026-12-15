import argparse
import hashlib
import json
import re
import time
from functools import lru_cache

import sentencepiece

from commit import Files, Root, Save, Scores
from stability import Quick, Predictor, Marks, Clean

Results = Root / "results"
Weights = Root / "models" / "gate" / "stability.npz"


@lru_cache(maxsize = 1)
def SourceEncoder():
    File = Root / "models" / "quick" / "src.spm.model"
    return sentencepiece.SentencePieceProcessor(model_file = str(File))



Numbers = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def Spell(Match):
    return Numbers[int(Match.group())]


@lru_cache(maxsize = 4096)
def Fragment(Word):
    if not Word[-1].isalpha():
        return False
    if len(Word) == 1:
        return Word not in ["a", "A", "I"]
    Pieces = SourceEncoder().encode(Word, out_type = str)
    return len(Pieces) > 1 and len(Pieces[-1]) <= 3


def Prepare(Text, Final, Mode):
    if Mode not in ["edge", "words", "mix", "match", "vote", "age", "aged", "check"]:
        return Text
    if not Final:
        Words = Text.rsplit(maxsplit = 1)
        if len(Words) == 2 and Fragment(Words[1]):
            Text = Words[0]
    if Mode in ["words", "mix", "match", "vote", "age", "aged", "check"]:
        Text = re.sub(r"(?<=\s)(?:[1-9]|10)(?=\s+[a-z])", Spell, Text)
    return Text


class Caption:
    def __init__(self, Setting, Model):
        self.Name = Setting
        Kind, Start, Step, Risk = Setting.split("-")
        self.Kind = Kind
        self.Next = int(Start) * 5120 + 160
        self.Step = int(Step) * 5120
        self.Threshold = int(Risk) / 100
        self.Model = Model
        self.Prefix = ""
        self.Source = ""
        self.Events = []
        self.Previous = []
        self.Times = []

    def Read(self, Moment, Source, Final):
        if not Source:
            return False
        Source = Prepare(Source, Final, self.Kind)
        if not Final:
            if self.Kind == "end":
                return False
            if Source == self.Source or Moment < self.Next:
                return False
            if len(Source.split()) < 2:
                return False
            self.Next = Moment + self.Step
        self.Source = Source
        return True

    def ByTime(self, Words, Features, Moment):
        Since = [Moment] * len(Words)
        Shared = 0
        for Left, Right in zip(Words, self.Previous):
            if Left != Right:
                break
            Since[Shared] = self.Times[Shared]
            Shared += 1
        Limit = Shared
        if self.Kind == "aged":
            Limit = len(Words)
        Scores = self.Model.Predict(Features)
        Count = 0
        Gain = 0
        Best = 0
        for Index in range(Limit):
            Delay = Moment - Since[Index]
            Threshold = self.Threshold
            if Delay >= 10240:
                Threshold = 0
            if Delay == 0:
                Threshold = 0.94
            if self.Kind == "check" and Delay < 10240:
                if Scores[Index] < Threshold:
                    break
            Gain += float(Scores[Index]) - Threshold
            if Gain > Best:
                Best = Gain
                Count = Index + 1
        self.Times = Since[Count:]
        self.Previous = Words[Count:]
        return Count

    def Select(self, Options, Features, Moment):
        Words = Options[0]
        if self.Kind in ["age", "aged", "check", "rawage"]:
            return self.ByTime(Words, Features, Moment)
        if self.Kind in ["local", "match", "mix", "blend", "vote", "voteplain"]:
            Shared = 0
            for A, B in zip(Words, self.Previous):
                if A != B:
                    break
                Shared += 1
            if self.Kind in ["local", "match"]:
                self.Previous = Words[Shared:]
                return Shared
        if self.Kind == "pair":
            Shared = 0
            for A, B in zip(Words, Options[1]):
                if Clean(A) != Clean(B):
                    break
                Shared += 1
            if self.Source.endswith((".", "!", "?", ",")):
                return Shared
            return max(0, min(len(Words) - 1, max(Shared, len(Words) - 2)))
        if self.Kind == "hold":
            return max(0, len(Words) - round(100 * self.Threshold))
        if self.Kind not in ["gate", "safe", "edge", "words", "mix", "blend", "vote", "voteplain"]:
            raise ValueError(self.Kind)
        Count = max(0, len(Words) - 6)
        Gains = 0
        Best = 0
        Scores = self.Model.Predict(Features[Count:])
        Start = Count
        for Index, Score in enumerate(Scores):
            Threshold = self.Threshold
            if self.Kind in ["vote", "voteplain"] and Start + Index < Shared:
                Threshold -= 0.22
            Gains += float(Score) - Threshold
            if Gains > Best:
                Best = Gains
                Count = Start + Index + 1
        if self.Kind in ["mix", "blend"]:
            Count = max(Shared, Count)
        if self.Kind in ["mix", "blend", "vote", "voteplain"]:
            self.Previous = Words[Count:]
        if self.Kind == "safe" and self.Source[-1] not in Marks:
            Count = min(Count, len(Words) - 1)
        return Count

    def Commit(self, Moment, Answer, Final):
        Options, Features = Answer
        Words = Options[0]
        if not Words:
            return
        if Final:
            Segment = " ".join(Words)
        else:
            Count = self.Select(Options, Features, Moment)
            Segment = " ".join(Words[:Count]).rstrip(Marks)
        if Segment:
            self.Events.append([Moment, Segment])
            self.Prefix = (self.Prefix + " " + Segment).strip()


def Stream(Batch, Translator, Size):
    Positions = [0] * len(Batch)
    Finished = {}
    while True:
        Waiting = {}
        for Index, (Row, State) in enumerate(Batch):
            Trace = Row["trace"]
            while Positions[Index] < len(Trace):
                Moment, Text = Trace[Positions[Index]]
                Positions[Index] += 1
                Final = Moment == Row["length"]
                if State.Read(Moment, Text, Final):
                    Key = (Final, State.Source, State.Prefix)
                    if Final:
                        Finished.setdefault(Key, []).append((State, Moment))
                    else:
                        Waiting.setdefault(Key, []).append((State, Moment))
                    break
        Final = not Waiting
        if Final:
            Waiting = Finished
        Keys = list(Waiting)
        for Index in range(0, len(Keys), Size):
            Group = Keys[Index:Index + Size]
            Pairs = [(Text, Published) for Ending, Text, Published in Group]
            Answers = Translator.Batch(Pairs, Final)
            for Key, Answer in zip(Group, Answers):
                for State, Moment in Waiting[Key]:
                    State.Commit(Moment, Answer, Final)
        if Final:
            return


def ModelWeights(Name):
    if Name == "opus":
        return Root / "models" / "gate-opus" / "stability.npz"
    return Weights


def Evaluate(Args):
    Split = Args.split
    Ids = Files(Split)
    if Args.count > 0:
        Ids = Ids[:Args.count]
    Input = Results / f"speech-{Split}-320"
    Folders = {}
    Model = None
    WeightFile = ModelWeights(Args.model)
    if any(Name.startswith(("gate-", "safe-", "edge-", "words-", "mix-", "blend-", "vote-", "voteplain-", "age-", "aged-", "rawage-", "check-")) for Name in Args.modes):
        Model = Predictor(WeightFile)
    for Mode in Args.modes:
        Folder = Results / f"{Split}-{len(Ids)}-{Args.model}-{Args.device}-{Mode}"
        Folder.mkdir(exist_ok = True, parents = True)
        Config = {"mode": Mode, "beam": 4, "device": Args.device, "batch": Args.batch,
                  "count": len(Ids), "split": Split, "group": Args.group, "modes": Args.modes}
        if Mode.startswith(("gate-", "safe-", "edge-", "words-", "mix-", "blend-", "vote-", "voteplain-", "age-", "aged-", "rawage-", "check-")):
            Config["weights"] = hashlib.sha256(WeightFile.read_bytes()).hexdigest()
        Record = Folder / "settings.json"
        if Record.exists() and json.loads(Record.read_text(encoding = "utf-8")) != Config:
            raise ValueError(f"Другие параметры в {Folder}")
        Save(Record, Config)
        Folders[Mode] = Folder
    Translation = Args.model
    if Translation == "opus":
        Translation = "large"
    Translator = Quick(Args.device, Args.threads, Translation)
    Start = time.monotonic()
    for Index in range(0, len(Ids), Args.group):
        Jobs = []
        Paths = []
        Group = Ids[Index:Index + Args.group]
        if all((Path / f"{Id}.json").exists() for Id in Group for Path in Folders.values()):
            continue
        for Id in Group:
            Row = json.loads((Input / f"{Id}.json").read_text(encoding = "utf-8"))
            for Mode, Folder in Folders.items():
                Jobs.append((Row, Caption(Mode, Model)))
                Paths.append(Folder / f"{Id}.json")
        Stream(Jobs, Translator, Args.batch)
        for File, (Row, State) in zip(Paths, Jobs):
            Save(File, {"length": Row["length"], "events": State.Events})
        Done = Index + len(Group)
        Elapsed = time.monotonic() - Start
        Left = Elapsed * (len(Ids) - Done) / Done
        print(f"{Done}/{len(Ids)}  {100 * Done / len(Ids):.1f}%  {Done / Elapsed:.2f} зап./с  Осталось {Left:.0f} с", flush = True)
    for Mode, Folder in Folders.items():
        print(Mode, flush = True)
        Scores(Folder, Split, Ids)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--model", choices = ["quick", "large", "opus"], default = "quick")
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--count", type = int, default = 0)
    Parser.add_argument("--group", type = int, default = 32)
    Parser.add_argument("--batch", type = int, default = 64)
    Parser.add_argument("--threads", type = int, default = 2)
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cpu")
    Parser.add_argument("modes", nargs = "+")
    Evaluate(Parser.parse_args())
