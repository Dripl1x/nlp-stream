import argparse
import time
from statistics import mean, median

from context_turn import Adaptive
from corpus import FilesHash, Read, Results, Save
from prebuffer import Keep
from replay import WriteTable
from turn_eval import Errors

Limits = [7, 15, 35, 80]
Levels = ["original", "moderate", "fast", "quiet", "fall"]


def Segments(Row, Probabilities, Setting):
    Detector = Adaptive(Setting)
    Begin = None
    Previous = 0
    Parts = []
    for I, (Energy, P) in enumerate(zip(Row["values"], Probabilities, strict = True)):
        Size = min(640, Row["size"] - I * 640)
        State = Detector.Tick(P, Energy, Size)
        if State != "wait" and Begin == None:
            Begin = I
        if State == "end":
            Parts.append((Previous, Begin, I + 1))
            Previous = I + 1
            Begin = None
    if Begin != None:
        Parts.append((Previous, Begin, len(Probabilities)))
    return Parts


def Capture(Row, Parts, Limit):
    Spans = []
    for Last, Detected, End in Parts:
        Start = max(Last, Detected - Limit)
        Count = Keep(Row["values"][Start:Detected], Limit)
        Spans.append(((Detected - Count) * 640, min(End * 640, Row["size"]), Detected * 640))
    Values = []
    for A, B in Row["marks"]:
        Included = [(X, Y, Z) for X, Y, Z in Spans if A < Y and B > X]
        First = Included[0][0] if Included else B
        Wait = Included[0][2] if Included else B
        Used = sum(min(Y, B) - max(A, X) for X, Y, Z in Included)
        if not 0 <= Used <= B - A:
            raise ValueError("Некорректная длина звука")
        Values.append((max(0, First - A), B - A - Used, max(0, Wait - A), min(16000, max(0, A - First))))
    return Values


def Compare(Split, Modes, Lengths, Progress = True):
    Paths = sorted((Results / f"energy-{Split}").glob("group-*.json"))
    Data = []
    for Path in Paths:
        Records = Read(Path)["rows"]
        Original = Read(Results / f"voice6-{Split}" / Path.name)
        Extra = {}
        if any(Mode != "original" for Mode in Modes):
            Extra = Read(Results / f"levels-{Split}" / Path.name)
        Data.append((Records, Original, Extra))
    Context = Read(Results / "context8-choice.json")["limits"]
    Table = []
    Start = time.monotonic()
    for Index, Mode in enumerate(Modes, 1):
        for Name in Data[0][0]:
            Added = 0
            Missed = 0
            Times = []
            CaptureByLimit = {Limit: [] for Limit in Lengths}
            for Rows, Original, Extra in Data:
                Row = Rows[Name]
                P = Original[Name] if Mode == "original" else Extra[Name][Mode]
                Parts = Segments(Row, P, Context)
                Points = [min(End * 640, Row["size"]) for Last, Found, End in Parts]
                Hits, A, B = Errors(Row, Points, Name == "native")
                Times.extend(Hits)
                Added += A
                Missed += B
                for Limit in Lengths:
                    CaptureByLimit[Limit].extend(Capture(Row, Parts, Limit))
            for Limit, Values in CaptureByLimit.items():
                Cuts, Loss, Wait, Lead = zip(*Values)
                if len(Cuts) != len(Times) + Missed:
                    raise ValueError("Неполная разметка")
                Table.append({"split": Split, "mode": Mode, "frames": Limit, "condition": Name,
                              "n": len(Cuts), "extra": Added, "missed": Missed, "correct": len(Times),
                              "median": median(Times), "mean": mean(Times),
                              "clipped": sum(T > 1920 for T in Cuts), "start_lost": sum(Cuts) / 16000,
                              "lost": sum(Loss) / 16000, "late": sum(T > 8000 for T in Wait),
                              "lead": sum(Lead) / 16000})
        if Progress:
            Elapsed = time.monotonic() - Start
            print(f"{Mode}  {Index}/{len(Modes)}   {Index / len(Modes):.1%}   Осталось {Elapsed * (len(Modes) - Index) / Index:.0f} c", flush = True)
    return Table


def Choose(Table):
    Costs = {}
    for Mode in Levels:
        for Limit in Limits:
            Cost = 0
            for Row in Table:
                if Row["mode"] != Mode or Row["frames"] != Limit:
                    continue
                Bad = 3 * Row["extra"] + 2 * Row["missed"] + Row["lost"] + 0.5 * Row["clipped"]
                Wait = 0.5 * Row["late"] + 0.15 * Row["lead"]
                Weight = 3 if Row["condition"] == "native" else 1
                Cost += Weight * (Row["mean"] + (Bad + Wait) / Row["n"])
            Costs[f"{Mode}-{Limit}"] = Cost
    Best = min(Costs, key = Costs.get)
    Level, Limit = Best.split("-")
    Files = ["levels.py", "start_eval.py", "prebuffer.py", "speech_turns.py", "context_turn.py",
             "turn_data.py", "turn_eval.py", "speech_data.py", "results/context8-choice.json"]
    return {"level": Level, "frames": int(Limit), "loss": Costs, "files": FilesHash(Files)}


def Evaluate(Split):
    Decision = Results / "start-choice.json"
    if Split == "dev":
        Report = Compare(Split, Levels, Limits)
        Plan = Choose(Report)
        if Decision.exists() and Read(Decision) != Plan:
            raise ValueError("Изменились условия выбора")
        if not Decision.exists():
            Save(Decision, Plan)
    else:
        Plan = Read(Decision)
        if Plan["files"] != FilesHash(list(Plan["files"])):
            raise ValueError("Изменились условия")
        Modes = list(dict.fromkeys(["original", Plan["level"]]))
        Lengths = sorted({7, Plan["frames"]})
        Report = Compare(Split, Modes, Lengths)
    Folder = Results / f"starts-{Split}"
    Folder.mkdir(exist_ok = True, parents = True)
    WriteTable(Folder / "comparison.csv", Report)
    Save(Folder / "comparison.json", Report)
    print(Plan["level"], Plan["frames"])
    for Row in Report:
        if Row["mode"] == Plan["level"] and Row["frames"] == Plan["frames"]:
            print(Row["condition"], Row["clipped"], round(Row["lost"], 2), Row["extra"], Row["missed"], flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Evaluate(Parser.parse_args().split)
