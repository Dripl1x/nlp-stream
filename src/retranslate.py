import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

from commit import Files, Root, Save, Scores
from publish import Caption, ModelWeights, Predictor, Quick, Spell, Stream

Results = Root / "results"
Series = ["strip-vote-3-1-93", "strip-vote-3-1-97", "strip-vote-3-1-99", "strip-vote-3-1-101",
          "strip-vote-3-1-103", "strip-aged-3-1-74", "strip-aged-3-1-80", "strip-aged-3-1-85",
          "strip-match-3-1-0", "strip-end-0-0-0", "period-vote-3-1-94", "period-vote-3-1-98",
          "period-vote-3-1-101", "period-aged-3-1-78", "period-aged-3-1-85", "period-match-3-1-0",
          "plain-vote-3-1-96", "plain-vote-3-1-100", "plain-aged-3-1-81", "plain-local-3-1-0"]


class Repeated(Caption):
    def __init__(self, Setting, Model):
        self.Style, Base = Setting.split("-", 1)
        super().__init__(Base, Model)

    def Read(self, Moment, Source, Final):
        if not Final and self.Style != "period":
            Source = Source.rstrip(".!?… ")
        if self.Style == "plain":
            Source = re.sub(r"(?<=\s)(?:[1-9]|10)(?=\s+[a-z])", Spell, Source)
            Kind = self.Kind
            self.Kind = "local"
            Ready = super().Read(Moment, Source, Final)
            self.Kind = Kind
            return Ready
        return super().Read(Moment, Source, Final)


def Digest(Path):
    return hashlib.sha256(Path.read_bytes()).hexdigest()


def Evaluate(Args):
    Split = Args.split
    Ids = Files(Split)
    Input = Results / f"relisten-{Split}-{Args.device}"
    Output = Results / f"revision-{Split}-{Args.device}"
    Output.mkdir(parents = True, exist_ok = True)
    Weights = ModelWeights("opus")
    Model = Predictor(Weights)
    Modes = Series
    Decision = Results / f"revision-dev-{Args.device}" / "choice.json"
    if Split == "test":
        Settings = json.loads(Decision.read_text(encoding = "utf-8"))
        Modes = list(dict.fromkeys(Settings.values()))
    Settings = {"modes": Modes, "batch": Args.batch, "group": Args.group, "split": Split, "beam": 4,
                "device": Args.device, "weights": Digest(Weights), "count": len(Ids),
                "source": Digest(Path(__file__)), "recognition": Digest(Input / "settings.json")}
    Config = Output / "settings.json"
    if Config.exists() and json.loads(Config.read_text(encoding = "utf-8")) != Settings:
        raise ValueError("Разные настройки")
    Save(Config, Settings)
    for Mode in Modes:
        (Output / Mode).mkdir(exist_ok = True)
    Translator = Quick(Args.device, 2, "large")
    Start = time.monotonic()
    for Index in range(0, len(Ids), Args.group):
        Jobs = []
        Paths = []
        Group = Ids[Index:Index + Args.group]
        if all((Output / Mode / f"{Id}.json").exists() for Id in Group for Mode in Modes):
            continue
        for Id in Group:
            Row = json.loads((Input / f"{Id}.json").read_text(encoding = "utf-8"))
            for Mode in Modes:
                Jobs.append((Row, Repeated(Mode, Model)))
                Paths.append(Output / Mode / f"{Id}.json")
        Stream(Jobs, Translator, Args.batch)
        for File, (Row, State) in zip(Paths, Jobs):
            Save(File, {"length": Row["length"], "events": State.Events})
        Done = Index + len(Group)
        Elapsed = time.monotonic() - Start
        Left = Elapsed * (len(Ids) - Done) / Done
        print(f"{Done}/{len(Ids)}  {100 * Done / len(Ids):.1f}%  {Done / Elapsed:.2f} зап./с  Осталось {Left:.0f} с", flush = True)
    Rows = {}
    for Mode in Modes:
        print(Mode, flush = True)
        Rows[Mode] = Scores(Output / Mode, Split, Ids)
    with (Output / "scores.csv").open("w", encoding = "utf-8-sig", newline = "") as Out:
        Writer = csv.writer(Out)
        Writer.writerow(["Mode"] + list(Rows[Modes[0]]))
        for Mode, Row in Rows.items():
            Writer.writerow([Mode] + list(Row.values()))
    if Split == "dev":
        Choice = {}
        for Key, Al, Laal in [("primary", 1.86, 1.96), ("fast", 1.70, 1.80), ("quality", 1.92, 2.01)]:
            Allowed = {}
            for Mode, Row in Rows.items():
                if Row["AL"] <= Al and Row["LAAL"] <= Laal and ("-vote-" in Mode or "-aged-" in Mode):
                    Allowed[Mode] = Row["BLEU"]
            if Allowed:
                Choice[Key] = max(Allowed, key = Allowed.get)
        Choice["previous"] = "strip-vote-3-1-99"
        Choice["agreement"] = "strip-match-3-1-0"
        Choice["end"] = "strip-end-0-0-0"
        Save(Decision, Choice)
        print(Choice, flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cuda")
    Parser.add_argument("--batch", type = int, default = 192)
    Parser.add_argument("--group", type = int, default = 80)
    Evaluate(Parser.parse_args())
