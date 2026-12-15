import argparse

from chain_scores import Scripts
from choose_speech import Alternative, CandidatesByBudget, CompareViews, Key, ReadRuns, Screen
from corpus import Digest, FilesHash, Hash, Read, Results, Save
from leading import Padding
from speech_policy import Minimum, TranslationModels
from talks import Scripts as TalkScripts
from replay import Load, PathFor, Provenance, Reports, Run


def Settings():
    Choices = Read(Reports / "finalists.json")
    Table = ReadRuns(False)
    Short = CandidatesByBudget(Table)
    if Short != Choices["screened"] or Hash(Table) != Choices["data"]:
        raise ValueError("Изменились результаты отбора")
    Eligible = {Key(Item) for Item in Short}
    Checked = [Row for Row in ReadRuns(True) if Key(Row) in Eligible]
    Views = CompareViews(Checked)
    if Views != Choices["views"]:
        raise ValueError("Изменился общий режим показа")
    if Checked != Choices["checked"] or Alternative(Checked, Views) != Choices["selected"]:
        raise ValueError("Изменился победитель")
    Best = Choices["selected"]
    View = Screen(Best)
    if View != Read(Reports / "view.json"):
        raise ValueError("Изменился предварительный показ")
    Name = Best["model"]
    Mode = Best["mode"]
    Rows = Load(PathFor("dev", Name, Best["tag"]), Mode)
    if Hash(Rows) != View["source"]:
        raise ValueError("Другие гипотезы перевода")
    return {"model": Name, "mode": Mode, "draft": View["draft"], "input": Best["input"]}


def Version(Name, Mode, Draft = "fluent", Input = ""):
    Prefix = Input + "-" if Input else ""
    return {"model": Name, "mode": Mode, "input": Input, "draft": Draft, "tag": "run-" + Prefix + Mode}


def ControlModes(Live):
    Prefix = "burst" if Live["mode"].startswith("burst") else ""
    Modes = [f"{Prefix}wait-strip-{K}" for K in range(1, 8)]
    return Modes + [Prefix + "local-strip-0"]


def ControlTag(Live):
    return "rules-" + (Live["input"] or "regular")


def Controls(Live):
    Expected = Read(Reports / "finalists.json")["selected"]
    Target = Expected["LAAL"]
    Folder = PathFor("dev", Live["model"], ControlTag(Live))
    Rows = Read(Folder / "summary.json")
    if [R["mode"] for R in Rows] != ControlModes(Live):
        raise ValueError("Другие правила сравнения")
    if any(R["model"] != Live["model"] or R["input"] != Live["input"] or R["split"] != "dev" for R in Rows):
        raise ValueError("У правил разные условия")
    Nearest = min(Rows[:-1], key = lambda R: (abs(R["LAAL"] - Target), R["LAAL"]))
    return {"wait": Nearest["mode"], "local": Rows[-1]["mode"], "target": Target, "results": Hash(Rows)}


def Variants(Live, Split, Rules = None):
    Selected = Live["model"]
    Mode = Live["mode"]
    Start = Live["input"]
    Strength = "".join(Char for Char in Selected if Char.isdigit()) or "100"
    Names = {"base": "base", "full": "full" + Strength, "mixed": "mixed" + Strength}
    Complete = TranslationModels(Selected)[0]
    if Complete not in Names.values():
        Names["combined"] = Complete
    Results = {}
    if Split != "ted":
        Results["v5"] = Version("base", "legacy")
        Results["v6"] = Version(Selected, Mode, Live["draft"], Start)
        if Split in ("test", "audit"):
            if Rules:
                for Label in ("wait", "local"):
                    Results[Label] = Version(Selected, Rules[Label], Live["draft"], Start)
            Reduced = "limited" + Mode.removeprefix("burst")
            if Mode.startswith("burst"):
                Reduced = "burst" + Reduced
            Results["limited"] = Version(Selected, Reduced, Live["draft"], Start)
            Type, Threshold = Mode.rsplit("-", 1)
            Rule = Type.split("-")[0].removeprefix("burst")
            if Rule in Minimum:
                Early = Mode.replace(Rule, "confirm")
                Results["immediate"] = Version(Selected, Early, Live["draft"], Start)
            for Direction, Difference in [("lower", -10), ("higher", 10)]:
                Value = min(99, max(1, int(Threshold) + Difference))
                Results[Direction] = Version(Selected, f"{Type}-{Value}", Live["draft"], Start)
            for Label, Model in Names.items():
                if Model != Selected:
                    Results[Label + "_gate"] = Version(Model, Mode, Live["draft"], Start)
            if Selected != "base":
                Results["adapted_legacy"] = Version(Selected, "legacy")
            if Start in Padding:
                Results["unpadded"] = Version(Selected, Mode, Live["draft"], "burst")
            if Mode.startswith("burst"):
                Results["regular"] = Version(Selected, Mode.removeprefix("burst"), Live["draft"])
    for Label, Model in Names.items():
        Results[Label + "_offline"] = Version(Model, "offline")
    return Results


def Comparisons(Choices):
    Pairs = []
    if "v5" in Choices:
        Pairs.append(["v5", "v6"])
    if "adapted_legacy" in Choices:
        Pairs.extend([["v5", "adapted_legacy"], ["adapted_legacy", "v6"]])
    if "wait" in Choices:
        Pairs.extend([["wait", "v6"], ["local", "v6"]])
    if "limited" in Choices:
        Pairs.append(["limited", "v6"])
        Pairs.extend([["lower", "v6"], ["v6", "higher"]])
    if "immediate" in Choices:
        Pairs.append(["immediate", "v6"])
    if "regular" in Choices:
        Pairs.append(["regular", "v6"])
    if "unpadded" in Choices:
        Pairs.extend([["regular", "unpadded"], ["unpadded", "v6"]])
    if "base_gate" in Choices:
        Pairs.append(["base_gate", "v6"])
    if any(K.endswith("_gate") for K in Choices):
        A = "full_gate" if "full_gate" in Choices else "v6"
        B = "mixed_gate" if "mixed_gate" in Choices else "v6"
        Pairs.append([A, B])
    if all(K in Choices for K in ("base_gate", "full_gate", "mixed_gate")):
        Pairs.extend([["full_gate", "v6"], ["mixed_gate", "v6"]])
    if "combined_offline" in Choices:
        Pairs.extend([["base_offline", "combined_offline"], ["full_offline", "combined_offline"]])
    Pairs.extend([["base_offline", "full_offline"], ["base_offline", "mixed_offline"],
                  ["full_offline", "mixed_offline"]])
    return Pairs


def Plan(Live):
    Files = ["freeze_speech.py", "leading.py", "opening.py", "gate_audit.py", "real_examples.py", "models/gate-speech/limited.npz", "models/gate-speech/risk.npz", "choose_speech.py", "audit_speech.py", "draft_study.py", "corpus.py", "quality.py",
             "draft.py", "fluent.py", "preview.py", "smooth_scores.py", "replay.py", "instant.py", "commit.py",
             "start_eval.py", "levels.py", "prebuffer.py", "results/start-choice.json", "ending.py", "results/end-choice.json",
             "context_eval.py", "context_turn.py", "results/context8-choice.json", "timing_scores.py", "realtime_eval.py",
             "combine.py", "merge_adapter.py", "external.py", "results/replay/finalists.json", "results/replay/view.json"]
    Rules = Controls(Live)
    Record = {"live": Live, "translation": TranslationModels(Live["model"]), "controls": Rules, "runs": {}, "versions": {}, "comparisons": {}, "code": {}, "flow_models": {},
              "scoring": FilesHash(Files), "chains": [["test", "400"], ["test", "native"], ["tatoeba", "400"]],
              "chains_code": FilesHash(Scripts), "talks_code": FilesHash(TalkScripts)}
    for Split in ["test", "audit", "tatoeba", "ted"]:
        Entries = Variants(Live, Split, Rules)
        Runs = []
        for Choice in Entries.values():
            Name = Choice["model"]
            Tag = Choice["tag"]
            Modes = [Choice["mode"]]
            Command = [Name, Modes, Tag, Choice["input"]]
            if Command not in Runs:
                Runs.append(Command)
            Key = Name + "/" + Tag
            if Key not in Record["code"]:
                Record["code"][Key] = Provenance(Name, Modes)
        Record["runs"][Split] = Runs
        Record["versions"][Split] = Entries
        Record["comparisons"][Split] = Comparisons(Entries)
    for Label in ["v5", "v6"]:
        Choice = Record["versions"]["test"][Label]
        Record["flow_models"][Label] = Record["code"][Choice["model"] + "/" + Choice["tag"]]
    return Record


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--controls", action = "store_true")
    Args = Parser.parse_args()
    File = Reports / "decision.json"
    Live = Settings()
    if Args.controls:
        Run("dev", Live["model"], ControlModes(Live), ControlTag(Live), Live["input"])
        print(Controls(Live))
        raise SystemExit(0)
    Record = Plan(Live)
    if File.exists():
        if Read(File) != Record:
            raise ValueError("Уже зафиксирован другой эксперимент")
    else:
        Save(File, Record)
    print(Record["live"])
    print("Контрольная сумма плана", Digest(File))
