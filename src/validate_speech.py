import argparse
import csv
import io
import json
import math
import zipfile

from resources import Digest, Fetch, Locations, Root, Target


def Prepare(FetchFiles, FleursOnly = False, Full = False):
    Hashes = json.loads(Target.read_text(encoding = "utf-8"))
    Required = (".tsv", ".zip", "latency.model")
    if Full:
        Required += ("src.spm.model",)
    Files = {Path: Url for Path, Url in Locations().items() if Path.endswith(Required)}
    Name = "data/fleurs/ru_ru_train.tsv"
    Files[Name] = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ru_ru/train.tsv"
    Hashes[Name] = "a18a051553daba44130d323ff8c7387dcde64ce855ade317c53209c0922885dc"
    for File, Url in Files.items():
        if FetchFiles:
            Fetch(File, Url, Hashes[File])
        elif not (Root / File).is_file() or Digest(Root / File) != Hashes[File]:
            raise ValueError(f"Проверьте {File}. Для загрузки запустите validate_speech.py --fetch")
    if FleursOnly:
        return
    from acl_data import Prepare as GetTalks
    if FetchFiles:
        GetTalks()
    from external import Manifest, Ted, TedHash
    if Digest(Manifest) != "c16cca648bb6c606e0a70d70eabff5c2237a153773ae9805b2beb27789b1d714":
        raise ValueError("Другие записи Tatoeba")
    if FetchFiles:
        Fetch("data/external/ted.csv", Ted, TedHash)
    elif not (Manifest.parent / "ted.csv").is_file() or Digest(Manifest.parent / "ted.csv") != TedHash:
        raise ValueError("Для загрузки TED запустите validate_speech.py --fetch")


def Published():
    from corpus import Corpus
    Labels = Corpus("test")
    Key = "evaluation_data_ids/s2tt_fleurs_ids/test_fleurs_eng-rus.ids"
    with zipfile.ZipFile(Root / "data" / "evaluation_data_ids.zip") as File:
        Expected = File.read(Key).decode("utf-8").splitlines()
    if len(Expected) != 636 or set(Labels) != set(Expected) or len({Row["key"] for Row in Labels.values()}) != 344:
        raise ValueError("Разные записи FLEURS")
    with zipfile.ZipFile(Root / "data" / "seamless_streaming.zip") as File:
        Text = File.read("streaming_metrics/s2tt.csv").decode("utf-8-sig")
    Rows = [Row for Row in csv.DictReader(io.StringIO(Text)) if Row["src"] == "eng" and Row["tgt"] == "rus"]
    Reference = min(Rows, key = lambda Row: (-float(Row["bleu13a"]), float(Row["LAAL"])))
    if [float(Reference[Key]) for Key in ("threshold", "bleu13a", "AL", "LAAL")] != [0.4, 23.9, 1.86, 1.96]:
        raise ValueError("Другие данные SeamlessStreaming")
    print("Список Meta, совпало", len(Labels), "из", len(Expected), flush = True)


def Same(A, B, Place):
    if isinstance(A, dict):
        if set(A) != set(B):
            raise ValueError(Place)
        for Key in A:
            Same(A[Key], B[Key], Place + "/" + Key)
    elif isinstance(A, list):
        if len(A) != len(B):
            raise ValueError(Place)
        for I, (Left, Right) in enumerate(zip(A, B)):
            Same(Left, Right, Place + "/" + str(I))
    elif isinstance(A, float):
        if not math.isclose(A, B, abs_tol = 0.000001, rel_tol = 0):
            raise ValueError(Place)
    elif A != B:
        raise ValueError(Place)


def Table(Folder, Rows, Comparison = None, Override = "comparison"):
    from corpus import Read
    Name = Folder.name
    Same(Rows, Read(Folder / f"{Override}.json"), Name)
    Columns = "comparison" if Override == "summary" else Override
    with (Folder / f"{Columns}.csv").open("r", encoding = "utf-8-sig", newline = "") as File:
        Records = list(csv.DictReader(File))
    if len(Records) != len(Rows):
        raise ValueError(Name)
    for I, (Record, Row) in enumerate(zip(Records, Rows)):
        for K, Value in Row.items():
            Stored = Record[K]
            if isinstance(Value, float):
                Same(Value, float(Stored), f"{Name}/{I}/{K}")
            elif str(Value if Value != None else "") != Stored:
                raise ValueError(f"{Name}/{I}/{K}")
    if Comparison != None:
        Same(Comparison, Read(Folder / "differences.json"), Name + "/differences")
    print(Name, len(Rows), "строк проверено", flush = True)


def Validate(Full):
    from audit_speech import Report
    from chain_scores import Evaluate, Output
    from corpus import Audit, FilesHash, Read
    from replay import Reports
    Audit()
    Published()
    Plan = Read(Reports / "decision.json")
    if Plan["scoring"] != FilesHash(list(Plan["scoring"])):
        raise ValueError("Изменились файлы расчёта метрик")
    All = []
    Details = {}
    for Split in Plan["runs"]:
        Rows, Difference = Report(Plan, Split)
        All.extend(Rows)
        Details[Split] = Difference
    Table(Reports, All, Details)
    All = []
    Details = {}
    for Split, Pause in Plan["chains"]:
        Rows, Difference = Evaluate(Split, Pause)
        All.extend(Rows)
        Details[f"{Split}-{Pause}"] = Difference
    Table(Output, All, Details)
    from gate_audit import Folder, Report as GateScores
    Rows = GateScores("audit") + GateScores("tatoeba")
    Table(Folder, Rows)
    from talks import Output as Talks, Report as TalkScores
    Table(Talks, TalkScores())
    if Full:
        Additional(Plan)


def Revisions(Records):
    from audit_speech import AsrWords
    from preview import Common
    Steps = 0
    Changes = 0
    Recordings = 0
    Deep = 0
    for Row in Records.values():
        Previous = []
        Maximum = 0
        for T, Text in Row["trace"]:
            Current = AsrWords(Text)
            if not Current or Current == Previous:
                continue
            if Previous:
                Steps += 1
                Lost = len(Previous) - Common(Previous, Current)
                Changes += int(Lost > 0)
                Maximum = max(Maximum, Lost)
            Previous = Current
        Recordings += int(Maximum > 0)
        Deep += int(Maximum > 1)
    return [Steps, Changes, Recordings, Deep]


def Learning():
    import hashlib
    from statistics import mean
    import numpy as np
    from corpus import Corpus, Hash, Read, Traces
    from gate_audit import Metrics
    from history import Risk
    from stability import Predictor
    Parts = {}
    for Split in ("fit", "dev"):
        Folder = Root / "data" / "prefixes" / Split
        Setup = Read(Folder / "settings.json")
        Labels = Corpus(Split)
        Same(Hash(Labels), Setup["labels"], Split + "/labels")
        Records = Traces(Split, Labels)
        Same(Hash(Records), Setup["recordings"], Split + "/recordings")
        if Split == "dev":
            Changes = Revisions(Records)
            print("Изменения расшифровки на dev", Changes, flush = True)
            Same(Changes, [6863, 3231, 386, 275], "dev/revisions")
        Examples = []
        Values = {Name: [] for Name in ("X", "Y", "keys")}
        for I in range(0, len(Labels), Setup["group"]):
            Stem = Folder / f"group-{I:04}"
            Examples.extend(Read(Stem.with_suffix(".json")))
            with np.load(Stem.with_suffix(".npz"), allow_pickle = False) as File:
                for Key in Values:
                    Values[Key].append(File[Key])
        Same(Examples, [I for I in Labels if I not in Setup["empty"]], Split + "/ids")
        X, Y, Keys = [np.concatenate(Entries) for Entries in Values.values()]
        if not (len(X) == len(Y) == len(Keys)) or not np.isfinite(X).all():
            raise ValueError(f"Ошибка в примерах {Split}")
        Numbers = {int(Labels[I]["key"]) for I in Examples}
        if not set(Keys).issubset(Numbers):
            raise ValueError(f"В {Split} попали посторонние примеры")
        Parts[Split] = X, Y, Keys
    Fingerprint = hashlib.sha256()
    TrainX, TrainY, TrainKeys = Parts["fit"]
    ValidX, ValidY, ValidKeys = Parts["dev"]
    for Data in [TrainX, TrainY, ValidX, ValidY, TrainKeys, ValidKeys]:
        Fingerprint.update(Data.tobytes())
    Folder = Root / "models" / "gate-speech"
    Summary = Read(Folder / "summary.json")
    Same(Fingerprint.hexdigest(), Summary["config"]["data"], "gate/data")
    X, Y, Keys = Parts["dev"]
    Teacher = Predictor(Root / "models" / "gate-opus" / "stability.npz")
    Auc = Metrics(Y[:, 1], Teacher.Predict(X[:, :23]))["ROC_AUC"]
    Same(Auc, Summary["text"], "gate/text")
    for Name, File in [("limited", "limited.npz"), ("ensemble", "risk.npz")]:
        Model = Risk(Folder / File)
        if Name == "limited" and np.any(Model.Values["0.weight"][:, :, 23:]):
            raise ValueError("В контроле появились признаки из истории")
        P = Model.Predict(X)
        Scores = [Metrics(Y[:, I], P[:, I])["ROC_AUC"] for I in range(3)]
        Same(Scores, Summary[Name], Name)
    print("Оценки классификатора проверены", len(Y), flush = True)
    Folder = Root / "models" / "prefix"
    Training = Read(Folder / "summary.json")
    Same(Digest(Root / "adapt.py"), Training["config"]["source"], "prefix/code")
    for Mode in Training["config"]["modes"]:
        Best = []
        for Seed in Training["config"]["seeds"]:
            History = Training["training"][f"{Mode}-{Seed}"]
            Curve = History["history"]
            if len(Curve) != Training["config"]["epochs"]:
                raise ValueError("Не все эпохи в журнале")
            Optimal = min(Curve, key = lambda Row: Row[2])
            Same(Optimal[0], History["best"], f"prefix/{Mode}/{Seed}")
            Best.append(Optimal)
        Values = {"full": mean(Row[2] for Row in Best), "partial": mean(Row[3] for Row in Best),
                  "epochs": [Row[0] for Row in Best]}
        Same(Values, Training[Mode], "prefix/" + Mode)
    print("Проверены выбранные эпохи и средние ошибки по журналам", flush = True)


def Boundaries(Split):
    from statistics import mean, median
    import numpy as np
    from corpus import FilesHash, Results, Read
    from start_eval import Segments
    from turn_eval import Run, Errors
    from turns import Original
    Record = Read(Results / "context8-choice.json")
    Same(FilesHash(list(Record["sources"])), Record["sources"], "context")
    Fast, Gap, Width, Threshold, Factor, Minimum = map(int, Record["dev"].split("-"))
    Same([Fast, Gap, 1.10, Width, Threshold / 100, 840, Factor, Minimum], Record["limits"], "context/limits")
    Mode = "context" if Split == "test" else Record["dev"]
    ResultsByCondition = {}
    for File in sorted((Results / f"energy-{Split}").glob("group-*.json")):
        Probabilities = Read(Results / f"voice{Record['gain']}-{Split}" / File.name)
        for Key, Row in Read(File)["rows"].items():
            Spans = Segments(Row, Probabilities[Key], Record["limits"])
            Ends = [min(End * 640, Row["size"]) for Last, Begin, End in Spans]
            Hits, Extra, Missed = Errors(Row, Ends, Key == "native")
            Item = ResultsByCondition.setdefault(Key, {"delays": [], "extra": 0, "missed": 0})
            Item["delays"].extend(Hits)
            Item["extra"] += Extra
            Item["missed"] += Missed
    Found = []
    Cost = 0
    for Key, Item in ResultsByCondition.items():
        Delays = Item["delays"]
        Extra = Item["extra"]
        Missed = Item["missed"]
        Average = round(mean(Delays), 4)
        Found.append({"split": Split, "mode": Mode, "condition": Key,
                      "correct": len(Delays), "extra": Extra, "missed": Missed,
                      "median": round(median(Delays), 4), "mean": Average,
                      "p90": round(float(np.quantile(Delays, 0.9)), 4)})
        Weight = 3.0 if Key == "native" else 0.35 if Key.startswith("400") else 1.0
        Cost += Weight * (Average + (3 * Extra + 2 * Missed) / (len(Delays) + Missed))
    Baseline = Run(Split, {"v5": Original})
    for Kind, Table, Name in [("turns", Baseline, "v5"), ("context8-turns", Found, Mode)]:
        File = Results / f"{Kind}-{Split}.csv"
        with File.open("r", encoding = "utf-8-sig", newline = "") as Csv:
            Expected = [Row for Row in csv.DictReader(Csv) if Row["mode"] == Name]
        Actual = [{K: str(V) for K, V in Row.items()} for Row in Table]
        Same(Actual, Expected, File.name)
        if len(Actual) != 7:
            raise ValueError(File.name)
    if Split == "dev":
        Same(Cost, Record["loss"][Mode], "context/loss")
        Same(min(Record["eligible"] or Record["loss"], key = Record["loss"].get), Mode, "context/choice")
    print(Split, "границы реплик проверены", flush = True)


def Opening():
    from functools import partial
    from corpus import Corpus, Hash, Read, Results
    from draft import Draft
    from draft_study import Check
    from opening import Profiles, Records, Starts
    from quality import Evaluate
    Folder = Results / "opening-dev" / "cpu-full100"
    Settings = Read(Folder / "settings.json")
    Labels, Audio = Records()
    Same(Settings["inputs"], Hash(Audio), "opening/inputs")
    Same(Settings["scores"], Hash(Labels), "opening/labels")
    Same(Settings["starts"], Starts, "opening/starts")
    All = []
    Rows = {Name: {} for Name in Starts}
    for File in sorted(Folder.glob("part-*.json")):
        for Name, Part in Read(File).items():
            Rows[Name].update(Part)
    for Name, Recordings in Rows.items():
        Scores = Evaluate(Labels, Recordings)
        for A, B, C in Profiles:
            View = Check(Recordings, partial(Draft, A, B, C))
            All.append({"start": Name, "first_limit": A, "third_limit": B, "later": C, **Scores, **View})
    Table(Folder, All)


def Reranking():
    from corpus import Hash, Read, Results
    from quality import Translation
    from replay import Inputs
    from rerank_speech import Choose
    Labels, Audio, English = Inputs("dev")
    Keys = sorted(Labels, key = lambda Id: len(English[Id]))
    for Model in ("base", "full100", "mixed100", "quarter100", "even100", "quarter125"):
        Path = Results / "rerank-dev" / "cpu" / Model
        Settings = Read(Path / "settings.json")
        Same(Hash(English), Settings["source"], Model)
        Same(Keys, Settings["ids"], Model)
        Data = {}
        for I in range(0, len(Keys), 16):
            Data.update(Read(Path / f"part-{I:04}.json"))
        if set(Labels) != set(Data) or any(len(Row["options"]) != 8 for Row in Data.values()):
            raise ValueError(f"{Model}, варианты перевода")
        with (Path / "scores.csv").open("r", encoding = "utf-8-sig", newline = "") as Csv:
            Expected = list(csv.DictReader(Csv))
        for Length, Agreement in [(0, 0), (0.02, 0.6)]:
            Predictions = {Id: Choose(Item, Length, Agreement) for Id, Item in Data.items()}
            Values = Translation(Labels, Predictions)
            Row = next(R for R in Expected if R["length"] == str(Length) and R["agreement"] == str(Agreement))
            for Name in ("BLEU", "chrF++"):
                Same(Values[Name], float(Row[Name]), Model + "/" + Name)
        print(Model, "выбор перевода проверен", flush = True)


def Curve():
    from figures import GetData
    from replay import Reports
    Data, Points = GetData()
    with (Reports / "curve.csv").open("r", encoding = "utf-8-sig", newline = "") as Csv:
        Rows = [{"seconds": float(R["seconds"]), "n": int(R["n"]), "v5": int(R["v5"]),
                 "v6": int(R["v6"])} for R in csv.DictReader(Csv)]
    Same(Data, Rows, "curve")
    print("Точки графика проверены", len(Data), flush = True)


def Starts(Split):
    from start_eval import Compare, Choose, Levels, Limits
    from corpus import Read, Results
    Folder = Results / f"starts-{Split}"
    Plan = Read(Results / "start-choice.json")
    Modes, Frames = Levels, Limits
    if Split == "test":
        Modes = list(dict.fromkeys(["original", Plan["level"]]))
        Frames = sorted({7, Plan["frames"]})
    Data = Compare(Split, Modes, Frames, False)
    Table(Folder, Data)
    if Split == "dev":
        Same(Choose(Data), Plan, "starts/selection")
    import ending
    Checks = ending.Compare(Split, ending.ModesFor(Split), False)
    ending.CheckBase(Split, Checks)
    Table(Results / f"endings-{Split}", Checks)
    if Split == "dev":
        Same(ending.Select(Checks), Read(Results / "end-choice.json"), "ending/selection")
    print(Split, "проверка начала и конца речи завершена", flush = True)


def Selection(Plan):
    from corpus import Corpus, FilesHash, Read, Results
    from freeze_speech import Comparisons, Controls, ControlTag, Settings, Variants
    from speech_policy import TranslationModels
    from timing_scores import Average, Review
    from replay import Load, PathFor, Reports
    from draft_study import Check
    from audit_speech import Factory
    from quality import Evaluate
    Same(FilesHash(list(Plan["scoring"])), Plan["scoring"], "scoring")
    Learning()
    Same(Settings(), Plan["live"], "live")
    Same(TranslationModels(Plan["live"]["model"]), Plan["translation"], "translation")
    Rules = Controls(Plan["live"])
    Same(Rules, Plan["controls"], "rules")
    Path = PathFor("dev", Plan["live"]["model"], ControlTag(Plan["live"]))
    for Row in Read(Path / "summary.json"):
        Scores = Evaluate(Corpus("dev"), Load(Path, Row["mode"]))
        Same(Scores, {K: Row[K] for K in Scores}, "rules/" + Row["mode"])
    for Split in ("test", "audit", "tatoeba", "ted"):
        Expected = Variants(Plan["live"], Split, Rules)
        Same(Expected, Plan["versions"][Split], Split + "/versions")
        Same(Comparisons(Expected), Plan["comparisons"][Split], Split + "/comparisons")
    Choice = Read(Reports / "finalists.json")
    for Row in Choice["checked"]:
        Records = Load(PathFor("dev", Row["model"], Row["tag"]), Row["mode"])
        Scores = Evaluate(Corpus("dev"), Records)
        Same(Scores, {K: Row[K] for K in Scores}, Row["tag"])
    Best = Choice["selected"]
    View = Read(Reports / "view.json")
    Records = Load(PathFor("dev", Best["model"], Best["tag"]), Best["mode"])
    Preview = Check(Records, Factory(Plan["live"]["draft"]))
    Same(Preview, {K: View["metrics"][K] for K in Preview}, "preview")
    print("Выбор на dev, проверено", len(Choice["checked"]), "вариантов", flush = True)
    Folder = Results / "latency" / "selected"
    Same(Plan["live"], Read(Folder / "settings.json")["settings"], "latency")
    Trials = []
    Source = None
    for File in sorted(Folder.glob("v?-*.json")):
        Trial = Read(File)
        if Source == None:
            Source = Trial["sentences"]
        Same(Source, Trial["sentences"], File.name)
        Computed = Review(Trial)
        Same(Computed, Trial["summary"], File.name)
        Name, Index = File.stem.split("-")
        Trials.append({"name": Name, "run": int(Index), **Computed})
    if {(R["name"], R["run"]) for R in Trials} != {(V, I) for V in ("v5", "v6") for I in (1, 2, 3)}:
        raise ValueError("Ожидалось три прогона для каждой версии")
    Table(Folder, Average(Trials), Override = "summary")


def Additional(Plan):
    from replay import Reports
    Selection(Plan)
    Opening()
    Reranking()
    from fragments import Folder as Fragments, Report as FragmentResults
    Table(Fragments, FragmentResults())
    Curve()
    Boundaries("dev")
    Boundaries("test")
    Starts("dev")
    Starts("test")
    from uncertainty import Study
    Table(Reports, Study(), Override = "uncertainty")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--fetch", action = "store_true")
    Choice = Parser.add_mutually_exclusive_group()
    Choice.add_argument("--full", action = "store_true")
    Choice.add_argument("--data", action = "store_true")
    Choice.add_argument("--selection", action = "store_true", help = "Проверка выбора моделей по dev без аудио")
    Args = Parser.parse_args()
    Prepare(Args.fetch, FleursOnly = Args.selection, Full = Args.full)
    if Args.data or Args.selection:
        Published()
        if Args.selection:
            from corpus import Read
            from replay import Reports
            Selection(Read(Reports / "decision.json"))
    else:
        Validate(Args.full)
    print("Проверка завершена")
