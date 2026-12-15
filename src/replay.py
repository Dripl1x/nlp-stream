import argparse
import csv
import time

from corpus import Check, Corpus, Digest, FilesHash, Hash, Normal, Read, Results, Root, Save, Traces
from external import TedRows
from leading import Padding
from merge_adapter import Data
from publish import Prepare, Stream
from quality import Evaluate, ScreenScores, Translation
from speech_policy import State, Translate, TranslationModels, Weights

Reports = Results / "replay"
Group = 48
Batch = 128
Beam = 8


def Provenance(Name, Modes):
    Paths = ["corpus.py", "quality.py", "speech_policy.py", "replay.py", "history.py", "publish.py",
             "stability.py", "consensus.py", "retranslate.py", "instant.py", "preview.py", "captions.py",
             "models/quick/src.spm.model", "models/latency.model"]
    if any(Mode.startswith("burst") for Mode in Modes):
        Paths.extend(["cadence.py", "leading.py"])
    if "legacy" in Modes:
        Paths.append("models/gate-opus/stability.npz")
    Learned = [Mode.removeprefix("burst") for Mode in Modes if Mode not in ("legacy", "offline")]
    if any(Mode.startswith("limited") for Mode in Learned):
        Paths.append("models/gate-speech/limited.npz")
    if any(not Mode.startswith("limited") for Mode in Learned):
        Paths.append("models/gate-speech/risk.npz")
    for Model in TranslationModels(Name):
        for File in ["model.bin", "source.spm", "target.spm", "shared_vocabulary.json", "config.json"]:
            Paths.append((Data(Model) / File).relative_to(Root).as_posix())
    return FilesHash(Paths)


def PathFor(Split, Name, Tag):
    return Reports / Split / Name / Tag


def WriteTable(File, Table):
    Columns = []
    for Row in Table:
        Columns.extend(Key for Key in Row if Key not in Columns)
    Temp = File.with_suffix(".writing")
    with Temp.open("w", encoding = "utf-8-sig", newline = "") as Out:
        Writer = csv.DictWriter(Out, fieldnames = Columns)
        Writer.writeheader()
        Writer.writerows(Table)
    Temp.replace(File)


def Offline(Ids, Sources, Model):
    Valid = [Id for Id in Ids if Sources[Id].strip()]
    Pairs = [(Sources[Id], "") for Id in Valid]
    Answers = Model.Batch(Pairs, True) if Pairs else []
    Predictions = {Id: "" for Id in Ids}
    for Id, Answer in zip(Valid, Answers):
        Options, Features = Answer.Pick("both")
        Predictions[Id] = " ".join(Options[0])
    return Predictions


def Streaming(Ids, Recordings, Translator, Models):
    Jobs = []
    Keys = []
    for Id in Ids:
        for Mode in Models:
            Keys.append((Id, Mode))
            Jobs.append((Recordings[Id], State(Mode, Models[Mode])))
    Stream(Jobs, Translator, Batch)
    Entries = {Mode: {} for Mode in Models}
    for (Id, Mode), (Recording, Decision) in zip(Keys, Jobs):
        Entries[Mode][Id] = {"events": Decision.Events, "steps": Decision.Steps, "length": Recording["length"]}
    return Entries


def Load(Folder, Mode):
    Settings = Read(Folder / "settings.json")
    Rows = {}
    for Index in range(0, Settings["count"], Settings["group"]):
        Data = Read(Folder / f"part-{Index:04}.json")
        Rows.update(Data[Mode])
    if len(Rows) != Settings["count"] or Hash(list(Rows)) != Settings["ids"]:
        raise ValueError(f"Не все записи в {Folder}")
    return Rows


def Inputs(Split, Alternate = ""):
    if Split == "ted":
        Rows = TedRows()
        Labels = {str(I): {"key": Normal(Row["en"]) or Row["en"], "target": Row["ru"], "source": Row["en"]} for I, Row in enumerate(Rows)}
        return Labels, {}, {Id: Row["source"] for Id, Row in Labels.items()}
    Labels = Corpus(Split)
    if Alternate:
        Recordings = {Id: Read(Results / f"{Alternate}-{Split}" / f"{Id}.json") for Id in Labels}
    else:
        Recordings = Traces(Split, Labels)
    Sources = {Id: Prepare(Row["trace"][-1][1], True, "vote") for Id, Row in Recordings.items()}
    return Labels, Recordings, Sources


def Run(Split, Name, Modes, Tag, Alternate = "", Plan = None):
    if Split != "dev":
        if not Plan or not Plan.is_file():
            raise ValueError("Для теста требуется зафиксированный план")
        Frozen = Read(Plan)
        Request = [Name, Modes, Tag, Alternate]
        if Request not in Frozen["runs"][Split]:
            raise ValueError("Запуск отсутствует в плане")
    for Mode in Modes:
        if Mode != "offline" and Mode.startswith("burst") != (Alternate == "burst" or Alternate in Padding):
            raise ValueError("Разное расписание для распознавания и перевода")
    if Split == "ted" and Modes != ["offline"]:
        raise ValueError("Для TED есть только текст")
    Labels, Recordings, Sources = Inputs(Split, Alternate)
    Ids = list(Labels)
    Folder = PathFor(Split, Name, Tag)
    Config = {"count": len(Ids), "split": Split, "translator": Name, "modes": Modes,
              "group": Group, "batch": Batch, "beam": Beam, "ids": Hash(Ids),
              "inputs": Hash([Recordings, Sources]), "references": Hash(Labels),
              "code": Provenance(Name, Modes), "alternate": Alternate}
    if Split != "dev":
        Config["decision"] = Digest(Plan)
        if Config["code"] != Frozen["code"][Name + "/" + Tag]:
            raise ValueError("Изменились версия кода или веса")
    Check(Folder, Config)
    Models = {Mode: Weights(Mode) for Mode in Modes if Mode != "offline"}
    Todo = []
    for Index in range(0, len(Ids), Group):
        File = Folder / f"part-{Index:04}.json"
        if not File.is_file():
            Todo.append((File, Ids[Index:Index + Group]))
    Total = sum(len(Block) for File, Block in Todo)
    Translator = None
    if Todo:
        Translator = Translate(Name, Beam)
    Start = time.monotonic()
    Done = 0
    for File, Block in Todo:
        Chunk = {}
        if Models:
            Chunk = Streaming(Block, Recordings, Translator, Models)
        if "offline" in Modes:
            Chunk["offline"] = Offline(Block, Sources, Translator)
        Save(File, Chunk)
        Done += len(Block)
        Time = time.monotonic() - Start
        print(f"{Split} {Name} {Tag}   {Done}/{Total}   {Done / Total:.1%}   {Done / Time:.2f} зап./с   Осталось {Time * (Total - Done) / Done:.0f} c", flush = True)
    Table = []
    for Mode in Modes:
        Rows = Load(Folder, Mode)
        if Mode == "offline":
            Values = Translation(Labels, Rows)
        else:
            Values = Evaluate(Labels, Rows)
            if Mode == "legacy":
                Values.update(ScreenScores(Rows))
        Table.append({"split": Split, "model": Name, "tag": Tag, "mode": Mode, "input": Alternate, **Values})
        print(Mode, " ".join(f"{K} {V:.4f}" for K, V in Values.items() if K in ["BLEU", "chrF++", "AL", "LAAL", "first", "edits"]), flush = True)
    WriteTable(Folder / "scores.csv", Table)
    Save(Folder / "summary.json", Table)
    return Table


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--models", nargs = "+", default = ["base"])
    Parser.add_argument("--tag", default = "full")
    Parser.add_argument("--modes", nargs = "+", default = ["offline"])
    Parser.add_argument("--input", default = "")
    Parser.add_argument("--plan", default = "")
    Args = Parser.parse_args()
    if Args.plan:
        Decision = Reports / "decision.json"
        for Part in Args.plan.split(","):
            for Model, Modes, Tag, Alternate in Read(Decision)["runs"][Part]:
                Run(Part, Model, Modes, Tag, Alternate, Decision)
    else:
        for Model in Args.models:
            Run("dev", Model, Args.modes, Args.tag, Args.input)
