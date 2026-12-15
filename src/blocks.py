"""Парное сравнение BLEU на одних и тех же потоках речи."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

Results = Path(__file__).resolve().parent / "results"
File = Results / "blocks.csv"
Settings = [
    ("test", "400", 29),
    ("test", "native", 29),
    ("tatoeba", "400", 43),
    ("acl6060", "native", 5),
]
Names = ["output", "reference", "match1", "match2", "match3", "match4",
         "total1", "total2", "total3", "total4"]
Fields = ["split", "pause", "block", "version", *Names]


def Read(Pathname):
    return json.loads(Pathname.read_text(encoding = "utf-8-sig"))


def ChainTexts(Split, Pause):
    from chain_scores import Corpus, Grade, Name, SourceData, Variants
    Folder = Name(Split, Pause)
    Setup = Read(Folder / "settings.json")
    Groups = Setup["groups"]
    Truth, Batches = SourceData(Folder, Corpus(Split), Groups)
    for Version in Variants:
        Parts = {}
        for I in range(0, len(Groups), Setup["batch"]):
            Parts.update(Read(Folder / f"{Version}-{I:03}.json"))
        Key = "old" if Version == "v5" else "new"
        Outputs = Grade(Truth, Batches, Parts, Pause == "native", Key)[1]
        for Id, Row in Truth.items():
            yield Id, Version, Outputs[Id], Row["target"]


def TalkTexts():
    from acl_data import References
    Russian = References()[1]
    for Id, Phrases in Russian.items():
        Ref = " ".join(Text for Index, Text in Phrases)
        for Version in ["v5", "v6"]:
            Data = Read(Results / "acl6060" / f"{Version}-{Id}.json")
            Text = " ".join(R["final"] for R in Data["rows"] if R["final"])
            yield Id, Version, Text, Ref


def Statistics():
    Method = BLEU(tokenize = "13a", effective_order = True)
    for Split, Pause, Size in Settings:
        Source = TalkTexts() if Split == "acl6060" else ChainTexts(Split, Pause)
        for Id, Version, Text, Target in Source:
            Score = Method.sentence_score(Text, [Target])
            Values = [Score.sys_len, Score.ref_len, *Score.counts, *Score.totals]
            yield [Split, Pause, Id, Version, *map(str, Values)]


def CorpusScore(Row):
    Output, Reference, *Counts = Row.tolist()
    return BLEU.compute_bleu(Counts[:4], Counts[4:], Output, Reference).score


def GroupScores(Data, Split, Pause, Size):
    Talks = Split == "acl6060"
    Versions = ["v5", "v6"] if Talks else ["v5", "pause", "v6"]
    if Talks:
        Table = Read(Results / "acl6060/comparison.json")
        Table = [R for R in Table if R["talk"] == "all"]
    else:
        Table = Read(Results / "chains/comparison.json")
        Table = [R for R in Table if R["split"] == Split and R["pause"] == Pause]
    Expected = {R["version"]: R["BLEU"] for R in Table}
    Groups = {}
    for S, P, Id, V, *Numbers in Data:
        if (S, P) != (Split, Pause):
            continue
        Group = Groups.setdefault(Id, {})
        Values = list(map(int, Numbers))
        if V not in Versions or V in Group or len(Values) != len(Names) or min(Values) < 0:
            raise ValueError((S, P, Id, V))
        if any(Values[6 + I] != max(0, Values[0] - I) or Values[2 + I] > Values[6 + I] for I in range(4)):
            raise ValueError("Неверные числа совпадений")
        Group[V] = Values
    if len(Groups) != Size or set(Expected) != set(Versions):
        raise ValueError("Неверное разбиение")
    for Group in Groups.values():
        if set(Group) != set(Versions) or len({Row[1] for Row in Group.values()}) != 1:
            raise ValueError("Разные потоки")
    if Talks:
        # Каждый раз убираем целый доклад у обеих версий.
        Counts = 1 - np.eye(Size, dtype = int)
    else:
        # Одни и те же кратности блоков для всех трёх систем.
        Random = np.random.default_rng(42)
        Counts = Random.multinomial(Size, np.full(Size, 1 / Size), size = 10000)
    Scores = {}
    for V in Versions:
        X = np.array([Groups[K][V] for K in sorted(Groups)], dtype = np.int64)
        Score = CorpusScore(X.sum(axis = 0))
        if not np.isclose(Score, Expected[V], rtol = 0, atol = 1e-8):
            raise ValueError((Split, Pause, V, Score, Expected[V]))
        Scores[V] = np.array([CorpusScore(Row) for Row in Counts @ X])
    for I, New in enumerate(Versions[1:], 1):
        for Old in Versions[:I]:
            Delta = Scores[New] - Scores[Old]
            if Talks:
                Key = "без одного доклада"
                Low, High = Delta.min(), Delta.max()
            else:
                Key = "интервал 95%"
                Low, High = np.quantile(Delta, [0.025, 0.975])
            Gain = Expected[New] - Expected[Old]
            print(Split, Pause, f"{New} − {Old}   {Gain:+.4f} BLEU, {Key} [{Low:+.4f}, {High:+.4f}]")


def Check(Rows):
    if {(R[0], R[1]) for R in Rows} != {(S, P) for S, P, N in Settings}:
        raise ValueError("Пропущен или добавлен набор данных")
    for Split, Pause, Size in Settings:
        GroupScores(Rows, Split, Pause, Size)


def Main(FromLogs):
    if FromLogs:
        Data = list(Statistics())
        Check(Data)
        if not File.exists():
            with File.open("x", encoding = "utf-8-sig", newline = "") as Out:
                Writer = csv.writer(Out)
                Writer.writerow(Fields)
                Writer.writerows(Data)
    with File.open("r", encoding = "utf-8-sig", newline = "") as Stream:
        Reader = csv.reader(Stream)
        if next(Reader) != Fields:
            raise ValueError("Изменены столбцы таблицы")
        Rows = list(Reader)
    if FromLogs:
        if Rows != Data:
            raise ValueError("Расхождение с журналами перевода")
    else:
        Check(Rows)
    print("Проверено строк", len(Rows))


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--from-logs", action = "store_true")
    Main(Parser.parse_args().from_logs)
