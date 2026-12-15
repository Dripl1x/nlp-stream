from collections import defaultdict
from random import Random
from statistics import median

import numpy as np

from audit_speech import AsrWords, EditCount, Pairs, TextOnly
from captions import Format
from corpus import Corpus, Digest, FilesHash, Hash, Read, Results, Root, Save
from quality import Times
from replay import Reports, WriteTable
from turn_eval import Errors

Output = Results / "chains"
Size = 12
Seed = 42
Variants = ["v5", "pause", "v6"]
Scripts = ["chains.py", "chain_scores.py", "sound.py", "stream.py", "context_turn.py", "turn_eval.py",
           "simul_live.py", "levels.py", "prebuffer.py", "start_eval.py", "results/start-choice.json",
           "ending.py", "results/end-choice.json",
           "graph_speech.py", "acoustic_graph.py", "leading.py", "gain.py", "speech_turns.py", "relisten.py", "cadence.py", "audit_speech.py",
           "results/context8-choice.json", "models/speech/v4_rnnt.ckpt"]


def Groups(Labels):
    Generator = Random(Seed)
    Recordings = defaultdict(list)
    for Id, Row in Labels.items():
        Recordings[Row["key"]].append(Id)
    Items = [Generator.choice(Ids) for Ids in Recordings.values()]
    Generator.shuffle(Items)
    return [Items[I:I + Size] for I in range(0, len(Items), Size)]


def Name(Split, Pause):
    return Output / f"{Split}-{Pause}"


def Joined(Labels, Ids, Key):
    return " ".join(Labels[Id][Key].strip() for Id in Ids)


def SourceData(Folder, Labels, ListOfIds):
    Raw = {}
    Truth = {}
    for I, Ids in enumerate(ListOfIds):
        Group = Read(Folder / f"audio-{I:03}.json")
        if Group["ids"] != Ids or len(Group["marks"]) != len(Ids):
            raise ValueError(f"Другие записи в блоке {I}")
        Truth[str(I)] = {"key": str(I), "target": Joined(Labels, Ids, "target"), "source": Joined(Labels, Ids, "source")}
        Raw[str(I)] = Group
    return Truth, Raw


def Grade(Truth, Recordings, Predicted, Native, Key):
    Predictions = {}
    Loss = []
    Extra = 0
    Lost = 0
    Delays = []
    Segments = 0
    OmittedAudio = 0
    Clipped = 0
    for I, Label in Truth.items():
        Group = Recordings[I]
        Spans = Group[Key]
        Audio = [(Span["start"], Span["start"] + Span["length"]) for Span in Spans]
        for A, B in Group["marks"]:
            Heard = [(max(A, X), min(B, Y)) for X, Y in Audio if X < B and Y > A]
            Cut = Heard[0][0] - A if Heard else B - A
            Clipped += int(Cut > 1920)
            OmittedAudio += B - A - sum(Y - X for X, Y in Heard)
        TimesFound = [Span["start"] + Span["length"] for Span in Spans]
        Match, Added, Omitted = Errors(Group, TimesFound, Native)
        Delays.extend(Match)
        Extra += Added
        Lost += Omitted
        Source = " ".join(Span["trace"][-1][1] for Span in Spans)
        Reference = AsrWords(Label["source"])
        Loss.append([EditCount(AsrWords(Source), Reference), len(Reference)])
        Parts = []
        for Number, Span in enumerate(Spans):
            Row = Predicted[f"{I}-{Number}"]
            if Row["length"] != Span["length"] or any(T not in dict(Span["trace"]) for T, V in Row["events"]):
                raise ValueError("Нарушена последовательность выпуска")
            Parts.append(Format(Times(Row)[0]))
        Predictions[I] = " ".join(Text for Text in Parts if Text)
        Segments += len(Parts)
    if Segments != len(Predicted):
        raise ValueError("Неверное число отрезков")
    Scores = TextOnly(Truth, Predictions)
    Mistakes, Size = np.sum(Loss, axis = 0)
    Scores.update({"WER": 100 * float(Mistakes) / Size.item(), "asr_errors": Mistakes.item(), "words": Size.item(),
                   "segments": Segments, "correct": len(Delays), "extra": Extra, "missed": Lost,
                   "median_end": median(Delays) if Delays else None,
                   "lost": OmittedAudio / 16000, "clipped": Clipped})
    return Scores, Predictions, []


def Evaluate(Split, Pause, Limit = 0):
    Labels = Corpus(Split)
    Ids = Groups(Labels)
    Folder = Name(Split, Pause)
    if Limit:
        Ids = Ids[:Limit]
        Folder = Folder / f"pilot-start-{Limit}"
    Settings = Read(Folder / "settings.json")
    if Settings["sources"] != Hash(Labels) or Settings["groups"] != Ids:
        raise ValueError("Изменились группы записей")
    if not Limit:
        if Settings["decision"] != Digest(Reports / "decision.json"):
            raise ValueError("Изменились параметры")
        Sources = FilesHash([Path for Path in Scripts if not Path.startswith("models/")])
        Reference = Read(Root / "resources.json")
        for Path in Scripts:
            if Path.startswith("models/"):
                Sources[Path] = Reference[Path]
        if Settings["scripts"] != Sources:
            raise ValueError("Изменился код")
    Truth, Batches = SourceData(Folder, Labels, Ids)
    Versions = {}
    Report = []
    Duration = sum(Group["size"] for Group in Batches.values()) / 16000
    for Variant in Variants:
        Key = "old" if Variant == "v5" else "new"
        Rows = {}
        for I in range(0, len(Ids), Settings["batch"]):
            Part = Read(Folder / f"{Variant}-{I:03}.json")
            Rows.update(Part)
        Data = Grade(Truth, Batches, Rows, Pause == "native", Key)
        Versions[Variant] = Data
        Report.append({"split": Split, "pause": Pause, "version": Variant, "sources": sum(map(len, Ids)),
                       "seconds": Duration, **Data[0]})
        print(Split, Pause, Variant, " ".join(f"{K} {V:.3f}" for K, V in Data[0].items()
                                             if K in ("BLEU", "chrF++", "WER", "extra", "missed")), flush = True)
    Paired = {}
    for A, B in [("v5", "v6"), ("v5", "pause"), ("pause", "v6")]:
        Metrics = Pairs(Truth, Versions[A], Versions[B])
        Metrics["WER"] = Versions[B][0]["WER"] - Versions[A][0]["WER"]
        Paired[f"{B} - {A}"] = Metrics
    return Report, Paired


def Report():
    Plan = Read(Reports / "decision.json")
    Table = []
    Difference = {}
    for Split, Pause in Plan["chains"]:
        Rows, Delta = Evaluate(Split, Pause)
        Table.extend(Rows)
        Difference[f"{Split}-{Pause}"] = Delta
    WriteTable(Output / "comparison.csv", Table)
    Save(Output / "comparison.json", Table)
    Save(Output / "differences.json", Difference)


if __name__ == "__main__":
    Report()
