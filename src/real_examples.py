import argparse
import time
from difflib import SequenceMatcher

import numpy as np

from consensus import Decoder
from corpus import Check, Corpus, FilesHash, Hash, Input, Read, Root, Save, Traces
from history import Fields, Head, Lower, Reader
from preview import Common
from publish import Prepare, Stream
from stability import Marks


class Observe(Reader):
    def __init__(self):
        super().__init__()
        self.Items = []
        self.Before = []

    def Select(self, Words, Rows, Moment):
        Repeat = Common(self.Before, Words)
        if self.Provisional:
            Repeat = 0
        self.Items.append((self.Source, self.Prefix, Words, Rows, Moment))
        self.Before = Words[Repeat:]
        return Repeat, []


def Align(Actual, Target):
    Marks = [0] * len(Actual)
    Matcher = SequenceMatcher(None, Actual, Target, autojunk = False)
    for First, Second, Length in Matcher.get_matching_blocks():
        for I in range(First, First + Length):
            Marks[I] = int(bool(Actual[I]))
    return Marks


def Finish(Translation, Pairs, Batch):
    Queue = list(dict.fromkeys(Pairs))
    Queue.sort(key = Size)
    Out = {}
    for Start in range(0, len(Queue), Batch):
        Block = Queue[Start:Start + Batch]
        Answers = Translation.Batch(Block, True)
        for Key, Answer in zip(Block, Answers):
            Options, Base = Answer.Pick("both")
            Out[Key] = Options[0]
    return Out


def Size(Pair):
    return len(Pair[0].split()) - len(Pair[1].split())


def Collect(Ids, Labels, Recordings, Translator, Batch):
    Jobs = [(Recordings[Id], Observe()) for Id in Ids]
    Stream(Jobs, Translator, Batch)
    Completed = {}
    Pairs = []
    for Id, (Audio, State) in zip(Ids, Jobs):
        Text = Prepare(Audio["trace"][-1][1], True, "vote")
        if not Text:
            raise ValueError(f"Пустое распознавание {Id}")
        Completed[Id] = Text
        Pairs.append((Text, ""))
        for Source, Prefix, Words, Rows, Moment in State.Items:
            Pairs.append((Text, Prefix))
    Teachers = Finish(Translator, Pairs, Batch)
    X = []
    Y = []
    Keys = []
    Examples = {}
    for Id, (Audio, State) in zip(Ids, Jobs):
        Reference = Lower(Labels[Id]["target"])
        Text = Completed[Id]
        Full = Teachers[Text, ""]
        Cuts = []
        for Source, Prefix, Words, Rows, Moment in State.Items:
            if not Rows:
                continue
            Target = Teachers[Text, Prefix]
            Previous = Lower(Prefix)
            Current = Head(Words)
            Future = Head(Target)
            Strict = Common(Current, Future)
            Present = Align(Current, Future)
            Real = Align(Previous + Current, Reference)[len(Previous):]
            for Index in range(max(0, len(Words) - 8), len(Words)):
                Good = int(Index < Strict and bool(Current[Index]))
                Match = Real[Index]
                if not Reference:
                    Match = -1
                X.append(Rows[Index])
                Y.append([Good, Present[Index], Match])
                Keys.append(int(Labels[Id]["key"]))
            Line = (Prefix + " " + " ".join(Words[:Strict])).strip().rstrip(Marks)
            Count = Common(Lower(Line), Head(Full))
            Stable = " ".join(Full[:Count]).rstrip(Marks)
            Cuts.append([Moment, Source, Stable, Prefix, Line])
        Examples[Id] = {"recognized": Text, "teacher": " ".join(Full), "cuts": Cuts}
    return np.array(X, np.float32), np.array(Y, np.int8), np.array(Keys, np.int32), Examples


def Folder(Split):
    return Root / "data" / "prefixes" / Split


def Config(Split, Group, Batch, Labels, Recordings):
    Names = ["corpus.py", "history.py", "real_examples.py", "instant.py", "consensus.py", "stability.py",
             "publish.py", "retranslate.py", "preview.py", "models/precise/model.bin",
             "models/precise/target.spm", "models/precise/source.spm",
             "models/quick/src.spm.model", str((Input(Split) / "settings.json").relative_to(Root).as_posix())]
    Skipped = [Id for Id in Labels if not Recordings[Id]["trace"][-1][1].strip()]
    if Skipped and Split != "fit":
        raise ValueError(f"Пустое распознавание в {Split}")
    return {"files": FilesHash(Names), "beam": 8, "batch": Batch, "group": Group, "split": Split, "empty": Skipped,
            "labels": Hash(Labels), "order": Hash(list(Labels)), "recordings": Hash(Recordings), "fields": Fields}


def Build(Translator, Split, Group = 64, Batch = 112):
    Labels = Corpus(Split)
    Recordings = Traces(Split, Labels)
    Target = Folder(Split)
    Settings = Config(Split, Group, Batch, Labels, Recordings)
    Check(Target, Settings)
    Ids = list(Labels)
    Left = []
    for I in range(0, len(Ids), Group):
        Stem = Target / f"group-{I:04}"
        if Stem.with_suffix(".npz").exists() and Stem.with_suffix(".json").exists():
            continue
        Left.append((Stem, Ids[I:I + Group]))
    Count = sum(len(Block) for Stem, Block in Left)
    Done = 0
    Start = time.monotonic()
    for Stem, Block in Left:
        Ready = [Id for Id in Block if Id not in Settings["empty"]]
        X, Y, Keys, Examples = Collect(Ready, Labels, Recordings, Translator, Batch)
        Save(Stem.with_suffix(".json"), Examples)
        Temp = Stem.with_suffix(".temp.npz")
        np.savez_compressed(Temp, X = X, Y = Y, keys = Keys)
        Temp.replace(Stem.with_suffix(".npz"))
        Done += len(Block)
        Cost = time.monotonic() - Start
        print(f"{Split}   {Done}/{Count}   {Done / Count:.1%}   {Done / Cost:.2f} зап./с   Осталось {Cost * (Count - Done) / Done:.0f} с", flush = True)


def Load(Split, Features = False):
    Target = Folder(Split)
    Params = Read(Target / "settings.json")
    Labels = Corpus(Split)
    Group = Params["group"]
    Batch = Params["batch"]
    if Config(Split, Group, Batch, Labels, Traces(Split, Labels)) != Params:
        raise ValueError(f"Не совпадают данные или параметры в {Target}")
    X = []
    Y = []
    Keys = []
    Examples = {}
    for I in range(0, len(Labels), Group):
        Stem = Target / f"group-{I:04}"
        if Features:
            with np.load(Stem.with_suffix(".npz"), allow_pickle = False) as Data:
                X.append(Data["X"])
                Y.append(Data["Y"])
                Keys.append(Data["keys"])
        else:
            Examples.update(Read(Stem.with_suffix(".json")))
    if Features:
        return np.vstack(X), np.vstack(Y), np.concatenate(Keys)
    if list(Examples) != [Id for Id in Labels if Id not in Params["empty"]]:
        raise ValueError("Разные списки записей")
    return Examples


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["fit", "dev", "both"], default = "both")
    Args = Parser.parse_args()
    Translator = Decoder(8)
    if Args.split in ["dev", "both"]:
        Build(Translator, "dev")
    if Args.split in ["fit", "both"]:
        Build(Translator, "fit")
