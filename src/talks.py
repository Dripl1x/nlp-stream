import argparse
import gc
import threading
import time
from collections import Counter, defaultdict

import numpy as np

from acl_data import Checks, Folder, Ids, References, TermHashes, Terms, VerifyAudio
from audit_speech import AsrWords, EditCount
from corpus import Check, Corpus, Digest, FilesHash, Normal, Rate, Read, Results, Save
from instant import Words
from preview import Common
from quality import Translation
from replay import Provenance, Reports, WriteTable

Output = Results / "acl6060"
Scripts = ["talks.py", "acl_data.py", "data/acl6060/segments.json", "revision_live.py",
           "steady_live.py", "instant_live.py", "results/consensus-dev-8/choice.json"]
Expected = "0c450ab4e83a17ce80d3b7a77eabf0c7efe3586e3e0c2ad675a59049b24b1179"


def Timing():
    File = Folder / "segments.json"
    if Digest(File) != Expected:
        raise ValueError("Разметка времени изменилась")
    return Read(File)


def Audit():
    English, Russian = References()
    Marks = Timing()
    for Lang, Labels, Tokenizer in [("en", English, AsrWords), ("ru", Russian, Words)]:
        Tags = Terms(Lang)
        Lines = (Folder / f"terms-{Lang}.txt").read_bytes().decode("utf-8-sig").splitlines()
        for Name in Ids:
            if any(Normal(Text) != Normal(Lines[I - 1]) for I, Text in Labels[Name]):
                raise ValueError(f"{Name}, {Lang}, разметка терминов")
            Ref = " ".join(Text for I, Text in Labels[Name])
            Count, Found = TermCount(Tags[Name], Tokenizer, Ref)
            if Count != Found or Count != len(Tags[Name]):
                raise ValueError(f"{Name}, {Lang}, число терминов")
    Phrases = set()
    for Name in Ids:
        Segments = Marks[Name]["segments"]
        if [Row[0] for Row in Segments] != [I for I, Line in English[Name]]:
            raise ValueError(Name)
        if any(not 0 <= Start < End <= Marks[Name]["size"] for I, Start, End, Code in Segments):
            raise ValueError(Name)
        if any(A[1] >= B[1] or A[2] >= B[2] for A, B in zip(Segments, Segments[1:])):
            raise ValueError(Name)
        Phrases.update(Normal(Text) for I, Text in English[Name])
    for Split in ("fit", "audit", "dev", "test", "tatoeba"):
        if Phrases.intersection(Normal(Row["source"]) for Row in Corpus(Split).values()):
            raise ValueError(Split)
    print("ACL 60/60", len(Ids), "докладов,", len(Phrases), "разных фраз", flush = True)


class Talk:
    def __init__(self, Wave):
        self.Wave = Wave
        self.Arrived = 0

    def Frames(self):
        for Start in range(0, len(self.Wave), 640):
            Frame = self.Wave[Start:Start + 640]
            self.Arrived += len(Frame)
            yield Frame


def TranslateFile(Wave, Session, Modern, Label):
    from realtime_eval import Clock
    from sound import Segments
    Source = Talk(Wave)
    Timer = Clock(Source)
    Session.Reset()
    Stream = Session.Stream(Timer.Frames()) if Modern else Segments(Timer.Frames(), 160)
    Rows = []
    Events = []
    Previous = ""
    Fixed = ""
    Start = time.monotonic()
    Printed = Start
    Packets = 0
    for Block, Final in Stream:
        Timer.Tick()
        English, Text, Size, End = Session.Read(Block, Final)
        Time = Timer.Tick()
        Packets += 1
        if not Session.Confirmed.startswith(Fixed) or not Text.startswith(Session.Confirmed):
            raise ValueError("Изменился подтверждённый текст")
        if Text != Previous or Session.Confirmed != Fixed:
            Previous = Text
            Fixed = Session.Confirmed
            Events.append([Timer.Arrival, Time, Text, Fixed])
        if End:
            Rows.append({"end": Timer.Arrival, "time": Time, "size": Size, "source": English,
                         "final": Text, "events": Events})
            Session.Reset()
            Events = []
            Previous = ""
            Fixed = ""
        Now = time.monotonic()
        if Now - Printed > 15:
            Printed = Now
            Done = Source.Arrived
            Total = len(Wave)
            RateNow = Done / Rate / (Now - Start)
            print(f"{Label}   {Done}/{Total}   {Done / Total:.1%}   {RateNow:.2f} с звука/с   Осталось {(Total - Done) / Rate / RateNow:.0f} c", flush = True)
    Timer.Tick()
    if Events or Source.Arrived != len(Wave):
        raise ValueError("Доклад обработан не полностью")
    return {"size": len(Wave), "compute": Timer.Cost, "queue_max": max(Timer.Queue),
            "queue_p95": float(np.quantile(Timer.Queue, 0.95)), "blocks": Packets, "rows": Rows}


def Plan():
    Path = Reports / "decision.json"
    Data = Read(Path)
    if Data["talks_code"] != FilesHash(Scripts):
        raise ValueError("Изменилась программа проверки докладов")
    return {"decision": Digest(Path), "input": Checks, "terms": TermHashes, "order": Ids, "scripts": Data["talks_code"]}


def Run():
    from simul_live import LiveConfig, Simultaneous
    from steady_live import SteadyLive
    from stream import Audio, torch
    from chain_scores import Scripts as ChainCode
    VerifyAudio()
    Info = Read(Reports / "decision.json")
    Check(Output, Plan())
    if FilesHash(ChainCode) != Info["chains_code"] or Info["scoring"] != FilesHash(list(Info["scoring"])):
        raise ValueError("Изменились условия перевода")
    for Version in ("v5", "v6"):
        Choice = Info["versions"]["test"][Version]
        if Provenance(Choice["model"], [Choice["mode"]]) != Info["flow_models"][Version]:
            raise ValueError(Version)
        Needed = [Name for Name in Ids if not (Output / f"{Version}-{Name}.json").exists()]
        if not Needed:
            continue
        Session = SteadyLive() if Version == "v5" else Simultaneous(LiveConfig())
        for I, Name in enumerate(Needed, 1):
            Sound = Audio(Folder / f"{Name}.wav", threading.Event())
            if len(Sound) != Timing()[Name]["size"]:
                raise ValueError(Name)
            Label = f"{Version} {Name} {I}/{len(Needed)}"
            Data = TranslateFile(Sound, Session, Version == "v6", Label)
            Data["version"] = Version
            Data["name"] = Name
            Data["decision"] = Digest(Reports / "decision.json")
            Data["captured"] = Version == "v6" and Session.Fast != None
            Save(Output / f"{Version}-{Name}.json", Data)
            print(Label, "завершён", len(Data["rows"]), "фрагментов", round(Data["compute"], 3), "с", flush = True)
        Session = None
        gc.collect()
        torch.cuda.empty_cache()


def Stable(Data):
    Sequence = []
    Edits = 0
    Erased = 0
    End = 0
    Done = 0
    for Row in Data["rows"]:
        if Row["time"] < Row["end"] or Row["time"] < Done or Row["end"] < End:
            raise ValueError("Порядок завершения фраз")
        WordsBefore = []
        Times = []
        Fixed = ""
        Text = ""
        for Arrival, Ready, Text, Confirmed in Row["events"]:
            if not End <= Arrival <= Row["end"] or not max(Done, Arrival) <= Ready <= Row["time"]:
                raise ValueError("Порядок показа")
            if not Confirmed.startswith(Fixed) or not Text.startswith(Confirmed):
                raise ValueError("Зафиксированное начало")
            Fixed = Confirmed
            Current = Words(Text)
            Prefix = Common(Current, WordsBefore)
            Erased += len(WordsBefore) - Prefix
            Edits += int(Prefix < len(WordsBefore))
            Times = Times[:Prefix] + [(Arrival, Ready)] * (len(Current) - Prefix)
            WordsBefore = Current
            End = Arrival
            Done = Ready
        if Text != Row["final"] or Text != Fixed:
            raise ValueError("Финальный текст")
        Sequence.extend((Word, A, B) for Word, (A, B) in zip(WordsBefore, Times))
        End = Row["end"]
        Done = Row["time"]
    return Sequence, Edits, Erased


def Triples(Labels, Items, Sequence):
    References = defaultdict(list)
    for (I, Text), (J, Begin, End, Code) in zip(Labels, Items, strict = True):
        if I != J:
            raise ValueError(I)
        Tokens = Words(Text)
        for Position in range(2, len(Tokens)):
            Key = tuple(Tokens[Position - 2:Position + 1])
            References[Key].append((Begin / Rate, End / Rate))
    All = [Word for I, Line in Labels for Word in Words(Line)]
    Counts = Counter(zip(All, All[1:], All[2:]))
    Heard = defaultdict(list)
    Tokens = [Word for Word, Arrival, Time in Sequence]
    for Position in range(2, len(Tokens)):
        Key = tuple(Tokens[Position - 2:Position + 1])
        Heard[Key].append(Sequence[Position][1:])
    Count = Correct = Early = Half = Computed = 0
    for Key, Bounds in References.items():
        if len(Bounds) != 1 or Counts[Key] != 1:
            continue
        Count += 1
        if len(Heard[Key]) != 1:
            continue
        Correct += 1
        Begin, End = Bounds[0]
        Arrival, Ready = Heard[Key][0]
        Early += int(Begin <= Ready < End)
        Half += int(Begin <= Ready <= End - 0.5)
        Computed += int(Begin <= Arrival <= End - 0.5)
    return {"triples": Count, "matched": Correct, "early": Early, "early_half": Half, "audio_half": Computed}


def TermCount(Terms, Tokenizer, Text):
    Expected = Counter(tuple(Tokenizer(Item)) for Item in Terms if Tokenizer(Item))
    Tokens = Tokenizer(Text)
    Counts = Counter()
    for N in set(map(len, Expected)):
        Counts.update(tuple(Tokens[I:I + N]) for I in range(len(Tokens) - N + 1))
    return Expected.total(), (Expected & Counts).total()


def Details(Data, Reference, English, Mark, EnglishTerms, RussianTerms):
    Sequence, Edits, Erased = Stable(Data)
    WordsIn = AsrWords(" ".join(Text for I, Text in English))
    WordsOut = AsrWords(" ".join(Row["source"] for Row in Data["rows"]))
    Mistakes = EditCount(WordsIn, WordsOut)
    En, EnHits = TermCount(EnglishTerms, AsrWords, " ".join(Row["source"] for Row in Data["rows"]))
    Ru, RuHits = TermCount(RussianTerms, Words, " ".join(Row["final"] for Row in Data["rows"]))
    Timely = Triples(Reference, Mark["segments"], Sequence)
    return {"seconds": Data["size"] / Rate, "compute": Data["compute"], "asr_errors": Mistakes,
            "asr_words": len(WordsIn), "words": len(Sequence), "edits": Edits, "erased": Erased,
            "terms_en": En, "terms_ru": Ru, "hits_en": EnHits, "hits_ru": RuHits,
            "phrases": len(Reference), "segments": len(Data["rows"]), **Timely}


def Summary(Stats, Labels, Hypotheses):
    Values = {Key: sum(Row[Key] for Row in Stats) for Key in Stats[0]}
    Scores = Translation(Labels, Hypotheses)
    Values["WER"] = Values["asr_errors"] * 100 / Values["asr_words"]
    for Lang in ["en", "ru"]:
        Values["recall_" + Lang] = 100 * Values["hits_" + Lang] / Values["terms_" + Lang]
    Values["rtf"] = Values["compute"] / Values["seconds"]
    Values["edits100"] = Values["edits"] * 100 / max(1, Values["words"])
    Values["erased100"] = Values["erased"] * 100 / max(1, Values["words"])
    Values["half_pct"] = Values["early_half"] * 100 / Values["triples"]
    return {**Scores, **Values}


def Report():
    Audit()
    Settings = Plan()
    if Read(Output / "settings.json") != Settings:
        raise ValueError("Другие данные ACL")
    English, Russian = References()
    Marks = Timing()
    En = Terms("en")
    Ru = Terms("ru")
    Table = []
    for Version in ("v5", "v6"):
        Rows = []
        Labels = {}
        Answers = {}
        for Name in Ids:
            Data = Read(Output / f"{Version}-{Name}.json")
            if Data["version"] != Version or Data["name"] != Name or Data["size"] != Marks[Name]["size"]:
                raise ValueError(Name)
            if Data["decision"] != Settings["decision"]:
                raise ValueError(Version)
            DetailsByTalk = Details(Data, Russian[Name], English[Name], Marks[Name], En[Name], Ru[Name])
            Rows.append(DetailsByTalk)
            Labels[Name] = {"key": Name, "target": " ".join(Line for I, Line in Russian[Name])}
            Answers[Name] = " ".join(Row["final"] for Row in Data["rows"] if Row["final"])
            Values = Summary([DetailsByTalk], {Name: Labels[Name]}, {Name: Answers[Name]})
            Table.append({"version": Version, "talk": Name, **Values})
        All = Summary(Rows, Labels, Answers)
        Table.append({"version": Version, "talk": "all", **All})
        print(Version, " ".join(f"{K} {All[K]:.3f}" for K in ["BLEU", "chrF++", "WER", "rtf", "edits100", "half_pct"]), flush = True)
    return Table


def Test():
    Audit()
    Data = {"rows": [
        {"events": [[0.4, 0.6, "На реке шёл", "На реке"], [0.8, 1.0, "На реке был", "На реке был"]],
         "final": "На реке был", "end": 0.8, "time": 1.0},
        {"events": [[1.8, 2.2, "тонкий лёд.", "тонкий лёд."]],
         "final": "тонкий лёд.", "end": 1.8, "time": 2.2}]}
    Sequence, Edits, Erased = Stable(Data)
    if Edits != 1 or Erased != 1 or len(Sequence) != 5:
        raise ValueError("Подсчёт исправлений")
    Sample = [(1, "На реке был тонкий лёд.")]
    Times = [(1, 0, 40000, "")]
    ExpectedValues = {"triples": 3, "matched": 3, "early": 3, "early_half": 1, "audio_half": 3}
    if Triples(Sample, Times, Sequence) != ExpectedValues:
        raise ValueError("Подсчёт троек слов")
    if Triples(Sample + Sample, Times + Times, Sequence)["triples"] != 0:
        raise ValueError("Не исключены повторяющиеся тройки")
    if Triples(Sample, Times, Sequence + Sequence)["matched"] != 0:
        raise ValueError("Не исключён повтор перевода")
    if Triples(Sample, [(1, 36800, 64000, "")], Sequence)["early"] != 0:
        raise ValueError("Засчитано совпадение до начала фразы")
    Marks = Timing()
    Russian = References()[1]
    for Name in Ids:
        Phrases = Russian[Name]
        Limits = Marks[Name]["segments"]
        Same = [(Word, Begin / Rate, Begin / Rate) for (I, Text), (J, Begin, End, Code)
                in zip(Phrases, Limits) for Word in Words(Text)]
        Scores = Triples(Phrases, Limits, Same)
        if Scores["triples"] != Scores["matched"] or Scores["early"] != Scores["matched"]:
            raise ValueError(f"{Name}, неполное совпадение эталона")
    SampleTerms = ["генерация", "Нейронная сеть", "фраза", "фраза"]
    if TermCount(SampleTerms, Words, "Нейронная сеть, фраза, генерация, генерация.") != (4, 3):
        raise ValueError("Подсчёт терминов")
    print("Учёт исправлений, терминов, пауз, совпадений и вычислений проверен")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--check", action = "store_true")
    Parser.add_argument("--scores", action = "store_true")
    Args = Parser.parse_args()
    if Args.check:
        Test()
    else:
        if not Args.scores:
            Run()
        Table = Report()
        WriteTable(Output / "comparison.csv", Table)
        Save(Output / "comparison.json", Table)
