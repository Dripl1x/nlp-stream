import argparse
import time
from functools import partial

from corpus import Check, FilesHash, Hash, Read, Results, Save
from draft import Draft
from draft_study import Check as Reading
from publish import Stream
from quality import Evaluate
from replay import Inputs, Provenance, State, Translate, Weights, WriteTable

Starts = {
    "original": ["490-0", "650-0"],
    "pad": ["490-320", "650-160"],
    "second": ["490-0", "650-160"],
    "wait": ["650-160"],
    "short": ["330-160", "490-320", "650-160"],
    "fast": ["410-0", "650-160"],
    "one": ["490-320"]
}
Profiles = [[0.10, 0.12, 0.9], [0.25, 0.25, 0.98], [0.35, 0.35, 1.1]]
Mode = "burststrict-strip-75"
Batch = 32


class Cache:
    def __init__(self, Model):
        self.Model = Model
        self.Saved = {}

    def Batch(self, Pairs, Final):
        New = [Pair for Pair in Pairs if (Pair, Final) not in self.Saved]
        if New:
            Answers = self.Model.Batch(New, Final)
            for Pair, Answer in zip(New, Answers):
                self.Saved[Pair, Final] = Answer
        return [self.Saved[Pair, Final] for Pair in Pairs]


def Records():
    Labels, Audio, English = Inputs("dev", "burst")
    Options = {}
    for File in sorted((Results / "onset").glob("part-*.json")):
        for Key, Values in Read(File).items():
            Options.setdefault(Key, {}).update(Values)
    Changed = {}
    for Key in Labels:
        Entry = Audio[Key]
        Original = Entry["trace"]
        if Entry["length"] <= 10400:
            raise ValueError("Короткая запись")
        Rest = [Step for Step in Original if Step[0] > 10400]
        for Name, Plan in Starts.items():
            First = [[int(Time.split("-")[0]) * 16, Options[Time][Key]] for Time in Plan]
            Sequence = First + Rest
            if Name == "original" and Sequence != Original:
                raise ValueError("Не совпал общий текст")
            Changed.setdefault(Name, {})[Key] = {"trace": Sequence, "length": Entry["length"]}
    return Labels, Changed


def Run(Model, Device):
    Labels, Audio = Records()
    Folder = Results / "opening-dev" / f"{Device}-{Model}"
    Config = {"files": FilesHash(["opening.py", "draft_study.py", "draft.py", "onset.py"]),
              "model": Model, "mode": Mode, "device": Device, "starts": Starts, "batch": Batch,
              "inputs": Hash(Audio), "scores": Hash(Labels), "order": Hash(list(Labels)),
              "translator": Provenance(Model, [Mode])}
    Check(Folder, Config)
    Ids = list(Labels)
    Groups = [(Folder / f"part-{I:04}.json", Ids[I:I + Batch]) for I in range(0, len(Ids), Batch)]
    Todo = [(File, Keys) for File, Keys in Groups if not File.is_file()]
    if Todo:
        Decoder = Translate(Model, Beam = 8, Device = Device)
        Gate = Weights(Mode)
        Start = time.monotonic()
        Total = sum(len(Keys) for File, Keys in Todo)
        Done = 0
        for File, Keys in Todo:
            Work = [(Id, Name) for Id in Keys for Name in Starts]
            Jobs = [(Audio[Name][Id], State(Mode, Gate)) for Id, Name in Work]
            Memo = Cache(Decoder)
            Stream(Jobs, Memo, 96)
            Entries = {}
            for (Id, Name), (Recording, Decision) in zip(Work, Jobs):
                Entries.setdefault(Name, {})[Id] = {"events": Decision.Events, "steps": Decision.Steps,
                                                     "length": Recording["length"]}
            Save(File, Entries)
            Done += len(Keys)
            Cost = time.monotonic() - Start
            print(f"{Model} {Done}/{Total}   {Done / Total:.1%}   {Done / Cost:.2f} зап./с   Осталось {Cost * (Total - Done) / Done:.0f} c   Разных запросов {len(Memo.Saved)}", flush = True)
    EvaluateStarts(Labels, Folder, Groups)


def EvaluateStarts(Labels, Folder, Groups):
    Table = []
    Rows = {Name: {} for Name in Starts}
    for File, Keys in Groups:
        for Name, Items in Read(File).items():
            Rows[Name].update(Items)
    for Name in Starts:
        Output = Evaluate(Labels, Rows[Name])
        for A, B, C in Profiles:
            Metrics = Reading(Rows[Name], partial(Draft, A, B, C))
            Values = {"start": Name, "first_limit": A, "third_limit": B, "later": C, **Output, **Metrics}
            Table.append(Values)
            print(Name, A, " ".join(f"{K} {Values[K]:.3f}" for K in ["BLEU", "LAAL", "show1", "show3", "stable3", "edits", "correct_start"]), flush = True)
    WriteTable(Folder / "comparison.csv", Table)
    Save(Folder / "comparison.json", Table)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--model", default = "full100")
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cpu")
    Args = Parser.parse_args()
    Run(Args.model, Args.device)
