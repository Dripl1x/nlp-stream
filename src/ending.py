import argparse
import time
from collections import deque
from statistics import median, mean

from context_turn import Adaptive
from corpus import FilesHash, Read, Results, Save
from replay import WriteTable
from start_eval import Capture
from turn_eval import Errors


class Ending(Adaptive):
    def __init__(self, Setting, Window, Confidence):
        self.Window = Window
        self.Confidence = Confidence
        super().__init__(Setting)

    def Reset(self):
        super().Reset()
        self.Voice = deque(maxlen = self.Window)

    def Tick(self, Probability, Level, Size):
        Result = super().Tick(Probability, Level, Size)
        if Result != "read" or self.Window == 0:
            return Result
        self.Voice.append(Probability)
        if self.Length < 16000 or self.Quiet < 640 * self.Window:
            return Result
        if self.Floor == None or self.Floor < 0.000015:
            return Result
        if sum(self.Voice) > self.Confidence * self.Window:
            return Result
        self.Background.clear()
        self.Background.extend(self.Energy)
        self.Reset()
        return "end"


def Choices():
    Modes = {"original": [0, 0]}
    for Width in [9, 10, 11, 12, 13]:
        for P in [0.05, 0.075, 0.10]:
            Modes[f"{Width * 40}-{round(P * 1000)}"] = [Width, P]
    return Modes


def Sections(Row, Scores, Rule):
    Parts = []
    Start = None
    Last = 0
    for I, (P, Level) in enumerate(zip(Scores, Row["values"], strict = True)):
        Size = min(640, Row["size"] - I * 640)
        Code = Rule.Tick(P, Level, Size)
        if Start == None and Code != "wait":
            Start = I
        if Code == "end":
            Parts.append((Last, Start, I + 1))
            Start = None
            Last = I + 1
    if Start != None:
        Parts.append((Last, Start, len(Scores)))
    return Parts


def Compare(Split, Modes, Progress = True):
    Opening = Read(Results / "start-choice.json")
    Limits = Read(Results / "context8-choice.json")["limits"]
    Level = Opening["level"]
    Groups = []
    for Path in sorted((Results / f"energy-{Split}").glob("group-*.json")):
        Trace = Read(Path)["rows"]
        if Level == "original":
            Scores = Read(Results / f"voice6-{Split}" / Path.name)
        else:
            Data = Read(Results / f"levels-{Split}" / Path.name)
            Scores = {Key: Row[Level] for Key, Row in Data.items()}
        Groups.append((Trace, Scores))
    Table = []
    Begin = time.monotonic()
    for I, (Name, Parameters) in enumerate(Modes.items(), 1):
        for Key in Groups[0][0]:
            Added = 0
            Missed = 0
            Delays = []
            Cuts = []
            for Rows, Probabilities in Groups:
                Row = Rows[Key]
                Detector = Ending(Limits, *Parameters)
                Parts = Sections(Row, Probabilities[Key], Detector)
                Times = [min(End * 640, Row["size"]) for Last, Start, End in Parts]
                Hits, Extra, Lost = Errors(Row, Times, Key == "native")
                Added += Extra
                Missed += Lost
                Delays.extend(Hits)
                Cuts.extend(Capture(Row, Parts, Opening["frames"]))
            Starts, Omitted, Late, Lead = zip(*Cuts)
            Table.append({"split": Split, "mode": Name, "condition": Key, "n": len(Cuts),
                          "extra": Added, "missed": Missed, "correct": len(Delays),
                          "median": median(Delays), "mean": mean(Delays),
                          "clipped": sum(T > 1920 for T in Starts), "start_lost": sum(Starts) / 16000,
                          "lost": sum(Omitted) / 16000, "late": sum(T > 8000 for T in Late), "lead": sum(Lead) / 16000})
        if Progress:
            Elapsed = time.monotonic() - Begin
            print(f"{Name}   {I}/{len(Modes)}   {I / len(Modes):.1%}   Осталось {Elapsed * (len(Modes) - I) / I:.0f} c", flush = True)
    return Table


def Select(Table):
    Costs = {}
    Base = {Row["condition"]: Row for Row in Table if Row["mode"] == "original"}
    Eligible = []
    for Mode in Choices():
        Rows = {Row["condition"]: Row for Row in Table if Row["mode"] == Mode}
        if len(Rows) != 7:
            raise ValueError(f"{Mode}, неполный набор условий")
        Good = True
        Cost = 0
        for Condition, Row in Rows.items():
            Before = Base[Condition]
            if Condition in ("1000", "560", "400"):
                if any(Row[K] > Before[K] for K in ("extra", "missed", "clipped")):
                    Good = False
            if Row["lost"] > Before["lost"] + 1.0 or Row["clipped"] > Before["clipped"] + 1:
                Good = False
            Pair = 3 * Row["extra"] + 2 * Row["missed"] + Row["lost"] + 0.5 * Row["clipped"]
            Weight = 3.0 if Condition == "native" else 1.0
            Cost += Weight * (Row["mean"] + Pair / Row["n"])
        Costs[Mode] = Cost
        if Good:
            Eligible.append(Mode)
    Best = min(Eligible, key = Costs.get)
    Files = ["ending.py", "context_turn.py", "start_eval.py", "prebuffer.py", "levels.py", "turn_eval.py",
             "results/start-choice.json", "results/context8-choice.json"]
    return {"selected": Best, "parameters": Choices()[Best], "loss": Costs,
            "eligible": Eligible, "files": FilesHash(Files)}


def ModesFor(Split):
    ChoicesForDev = Choices()
    if Split == "dev":
        return ChoicesForDev
    Plan = Read(Results / "end-choice.json")
    if Plan["files"] != FilesHash(list(Plan["files"])):
        raise ValueError("Изменились условия выбора границы")
    return {"original": ChoicesForDev["original"], Plan["selected"]: Plan["parameters"]}


def CheckBase(Split, Table):
    Opening = Read(Results / "start-choice.json")
    Sources = Read(Results / f"starts-{Split}" / "comparison.json")
    Base = {R["condition"]: R for R in Sources if R["frames"] == Opening["frames"] and R["mode"] == Opening["level"]}
    for Row in Table:
        if Row["mode"] == "original" and any(Base[Row["condition"]][K] != V for K, V in Row.items() if K != "mode"):
            raise ValueError("Не совпадают результаты исходного детектора")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Split = Parser.parse_args().split
    Table = Compare(Split, ModesFor(Split))
    CheckBase(Split, Table)
    File = Results / "end-choice.json"
    if Split == "dev":
        Plan = Select(Table)
        if File.exists() and Read(File) != Plan:
            raise ValueError("Уже выбран другой детектор")
        if not File.exists():
            Save(File, Plan)
    Choice = Read(File)["selected"]
    Folder = Results / f"endings-{Split}"
    Folder.mkdir(exist_ok = True, parents = True)
    WriteTable(Folder / "comparison.csv", Table)
    Save(Folder / "comparison.json", Table)
    for Row in Table:
        if Row["mode"] == Choice:
            print(Choice, Row["condition"], Row["extra"], Row["missed"], round(Row["median"], 3), flush = True)
