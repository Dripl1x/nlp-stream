"""Пересчёт по журналу FLEURS без загрузки моделей распознавания и перевода."""

import argparse
import csv
import gzip
import json
import math
import re
import zipfile
from pathlib import Path
from statistics import mean, median

import sacrebleu

Root = Path(__file__).resolve().parent
Folder = Root / "results"
Rate = 16000


def ReadRows():
    with gzip.open(Folder / "fleurs.jsonl.gz", "rt", encoding = "utf-8") as File:
        Rows = [json.loads(Line) for Line in File]
    if len(Rows) != 636 or len({R["id"] for R in Rows}) != 636 or len({R["key"] for R in Rows}) != 344:
        raise ValueError("Неполный тест или дубли идентификаторов")
    return Rows


def Official(Rows):
    # Проверка по оригинальным файлам после запуска resources.py --scores.
    import sentencepiece
    from resources import Digest
    Hashes = json.loads((Root / "resources.json").read_text(encoding = "utf-8"))
    for Name in ("data/evaluation_data_ids.zip", "data/seamless_streaming.zip", "models/latency.model",
                 "data/fleurs/en_us_test.tsv", "data/fleurs/ru_ru_test.tsv"):
        if not (Root / Name).exists() or Digest(Root / Name) != Hashes[Name]:
            raise ValueError("Сначала выполните python resources.py --scores")
    with zipfile.ZipFile(Root / "data/evaluation_data_ids.zip") as Z:
        Ids = Z.read("evaluation_data_ids/s2tt_fleurs_ids/test_fleurs_eng-rus.ids").decode().splitlines()
    if [R["id"] for R in Rows] != Ids:
        raise ValueError("Отличается список записей Meta")
    English = {}
    Russian = {}
    for Lang in ["en_us", "ru_ru"]:
        Lines = (Root / "data/fleurs" / (Lang + "_test.tsv")).read_text(encoding = "utf-8").splitlines()
        for Line in Lines:
            Key, Name, Text = Line.split("\t")[:3]
            if Lang == "en_us":
                English[Name.removesuffix(".wav")] = (Key, Text.strip())
            else:
                Russian[Key] = Text
    Tokenizer = sentencepiece.SentencePieceProcessor(model_file = str(Root / "models/latency.model"))
    for Row in Rows:
        if English[Row["id"]] != (Row["key"], Row["source"]) or Russian[Row["key"]] != Row["target"]:
            raise ValueError("Не совпадают эталоны FLEURS")
        if len(Tokenizer.encode(Row["target"])) != Row["reference_tokens"]:
            raise ValueError("Разная длина эталона")
    with zipfile.ZipFile(Root / "data/seamless_streaming.zip") as Z:
        Table = csv.DictReader(Z.read("streaming_metrics/s2tt.csv").decode("utf-8-sig").splitlines())
        Scores = [R for R in Table if R["src"] == "eng" and R["tgt"] == "rus"]
    Best = min(Scores, key = lambda R: (-float(R["bleu13a"]), float(R["LAAL"])))
    print("SeamlessStreaming, данные Meta", {K: Best[K] for K in ("threshold", "bleu13a", "AL", "LAAL")})
    return Tokenizer


def Words(Line):
    return re.findall(r"\b\w+\b", Line.casefold())


def Common(A, B):
    return next((I for I, (U, V) in enumerate(zip(A, B)) if U != V), min(len(A), len(B)))


def Tokens(Tokenizer, Record):
    Times = []
    for T, Fragment in Record["commits"]:
        Times.extend([T] * len(Tokenizer.encode(Fragment)))
    if len(Tokenizer.encode(Record["text"])) != len(Times):
        Times = []
        Parts = []
        Prior = []
        for T, Fragment in Record["commits"]:
            Parts.append(Fragment)
            Now = Tokenizer.encode(" ".join(Parts))
            N = Common(Prior, Now)
            Times = Times[:N] + [T] * (len(Now) - N)
            Prior = Now
    if Times != Record["token_times"]:
        raise ValueError("Моменты подтверждения токенов расходятся")


def Delay(Times, End, Length):
    if not Times:
        return End / Rate
    Last = Times.index(End) + 1 if End in Times else len(Times)
    Ideal = End * (Last - 1) / (2 * Length)
    return (sum(Times[:Last]) / Last - Ideal) / Rate


def Visible(History):
    # Последнее появление каждого префикса считаем с конца записи.
    Final = Words(History[-1][1])
    Count = len(Final)
    Stable = [None] * Count
    for Time, Line in reversed(History):
        Count = min(Count, Common(Final, Words(Line)))
        if not Count:
            break
        Stable[:Count] = [Time / Rate] * Count
    Changes = 0
    Lost = 0
    Old = []
    Item = {}
    for T, Line in History:
        New = Words(Line)
        Cut = len(Old) - Common(Old, New)
        Changes += int(Cut > 0)
        Lost += Cut
        for K in (1, 3, 5):
            if len(Old) < K <= len(New) and len(Final) >= K:
                Item.setdefault(f"show{K}", T / Rate)
        Old = New
    for K in (1, 3, 5):
        if len(Final) >= K:
            Item[f"stable{K}"] = Stable[K - 1]
    return {**Item, "edits": Changes, "erased": Lost, "word_times": Stable}


def Timing(Row, Record, Tokenizer):
    End = Row["samples"]
    Times = Record["token_times"]
    Reference = Row["reference_tokens"]
    for Marks in [Times, [T for T, Text in Record["screen"]], [T for T, Text in Record["commits"]]]:
        if sorted(Marks) != Marks or any(T < 0 or T > End for T in Marks):
            raise ValueError("Некорректное время вывода")
    if Record["text"] != " ".join(Segment for T, Segment in Record["commits"]).strip():
        raise ValueError("Разная последовательность слов в ответе и подтверждениях")
    if Words(Record["screen"][-1][1]) != Words(Record["text"]):
        raise ValueError("Конечные субтитры не совпали с переводом")
    if Tokenizer:
        Tokens(Tokenizer, Record)
    Display = Visible(Record["screen"])
    First = Times[0] if Times else End
    return {**Display, "early": int(First < End), "first": First / Rate,
            "AL": Delay(Times, End, Reference), "LAAL": Delay(Times, End, max(Reference, len(Times))),
            "before_end": sum(T < End / Rate for T in Display["word_times"]),
            "before_half": sum(T <= End / Rate - 0.5 for T in Display["word_times"])}


def ErrorRate(Rows):
    Total = 0
    Errors = 0
    for Row in Rows:
        A, B = [re.findall(r"[a-z0-9]+", Row[K].lower()) for K in ("source", "heard")]
        Total += len(A)
        Costs = list(range(len(B) + 1))
        for I, X in enumerate(A, 1):
            Diagonal = Costs[0]
            Costs[0] = I
            for J, Y in enumerate(B, 1):
                Last = Costs[J]
                Costs[J] = min(Last + 1, Costs[J - 1] + 1, Diagonal + (X != Y))
                Diagonal = Last
        Errors += Costs[-1]
    return 100 * Errors / Total


def Evaluate(Rows, Name, Tokenizer):
    Answers = [R["versions"][Name] for R in Rows]
    Pred = [A["text"] for A in Answers]
    Ref = [[R["target"] for R in Rows]]
    Data = {"n": len(Rows), "BLEU": sacrebleu.corpus_bleu(Pred, Ref, tokenize = "13a").score,
            "chrF++": sacrebleu.corpus_chrf(Pred, Ref, word_order = 2).score}
    if "screen" not in Answers[0]:
        return Data
    Stats = [Timing(R, A, Tokenizer) for R, A in zip(Rows, Answers, strict = True)]
    for K in ("AL", "LAAL"):
        Data[K] = mean(R[K] for R in Stats)
    Data["early"] = sum(R["early"] for R in Stats)
    Data["first"] = median(R["first"] for R in Stats)
    for K in (1, 3, 5):
        Items = [R for R in Stats if f"stable{K}" in R]
        Data[f"n{K}"] = len(Items)
        if Items:
            for Field in [f"show{K}", f"stable{K}"]:
                Data[Field] = round(median(R[Field] for R in Items), 4)
    for K in ("edits", "erased"):
        Data[K] = round(mean(R[K] for R in Stats if R["word_times"]), 4)
    Data["within_2"] = sum(R.get("stable3", math.inf) <= 2 for R in Stats)
    Data["final_words"] = sum(len(R["word_times"]) for R in Stats)
    for K in ("before_end", "before_half"):
        Data[K] = sum(R[K] for R in Stats)
    return Data


def Example(Rows, Key):
    Row = next((R for R in Rows if R["id"] == Key), None)
    if not Row:
        raise ValueError("Нужен идентификатор записи из FLEURS")
    print(Row["source"], Row["target"], sep = "\n")
    for Name in ("v5", "v6"):
        Last = ""
        for T, Line in Row["versions"][Name]["screen"]:
            if Line != Last:
                print(f"{Name}   {T / Rate:6.3f} с   {Line}")
                Last = Line


def StableMatch(Row, Answer, Stats, Length, Deadline):
    WordsRef = Words(Row["target"])
    Text = Words(Answer["screen"][-1][1])
    Parts = {tuple(WordsRef[I:I + Length]) for I in range(len(WordsRef) - Length + 1)}
    for Right, Time in enumerate(Stats["word_times"], 1):
        if Right >= Length and Time <= Deadline and tuple(Text[Right - Length:Right]) in Parts:
            return 1
    return 0


def Intervals(Rows):
    import numpy as np
    from uncertainty import Draw, Metrics, Samples, Seed
    Labels = {R["id"]: R for R in Rows}
    Index, Weights = Draw(Labels)
    Series = {}
    for Name in ("v5", "v6", "wait", "local"):
        Texts = {}
        Details = []
        for R in Rows:
            Record = R["versions"][Name]
            Texts[R["id"]] = Record["text"]
            Values = Timing(R, Record, None)
            Pair = StableMatch(R, Record, Values, 2, 2)
            Triple = StableMatch(R, Record, Values, 3, R["samples"] / Rate - 0.5)
            Details.append({"id": R["id"], "matches": (Pair, Triple),
                            "final_words": len(Values["word_times"]), **Values})
        Series[Name] = Metrics(Labels, Texts, Details, Index, Weights)
    for Name in ("v5", "wait", "local"):
        Series["v6 - " + Name] = {K: V - Series[Name][K] for K, V in Series["v6"].items()}
    Actual = {(Name, K): (float(V[0]), *np.quantile(V[1:], [0.025, 0.975]))
              for Name, Scores in Series.items() for K, V in Scores.items()}
    Count = len(Actual)
    print("Парные интервалы 95%, разность v6 и v5")
    with (Folder / "replay/uncertainty.csv").open("r", encoding = "utf-8-sig", newline = "") as Table:
        for R in csv.DictReader(Table):
            if R["split"] != "test":
                continue
            Key = R["version"], R["metric"]
            Config = [int(R[K]) for K in ("draws", "seed", "groups", "recordings")]
            if Key not in Actual or Config != [Samples, Seed, Weights.shape[1], len(Rows)]:
                raise ValueError(f"Другая выборка для {Key}")
            Estimate, Low, High = Actual.pop(Key)
            if not np.allclose([Estimate, Low, High], [float(R[K]) for K in ("value", "low", "high")],
                               rtol = 0, atol = 1e-6):
                raise ValueError(f"Не совпадают границы интервала для {Key}")
            if Key[0] == "v6 - v5":
                print(f"{Key[1]:24} {Estimate:8.4f}  [{Low:8.4f}, {High:8.4f}]")
    if Actual:
        raise ValueError("В таблице есть пропуски")
    print("Проверено интервалов", Count)


def Verify(Rows, Tokenizer):
    with (Folder / "replay/comparison.csv").open("r", encoding = "utf-8-sig", newline = "") as Table:
        Scores = {Row["version"]: Row for Row in csv.DictReader(Table) if Row["split"] == "test"}
    Error = ErrorRate(Rows)
    if not all(set(Row["versions"]) == set(Scores) for Row in Rows):
        raise ValueError("Не совпадают версии")
    print("FLEURS, 636 записей, 344 предложения")
    print("Вариант              BLEU    chrF++      LAAL, с")
    for Name, Summary in Scores.items():
        Data = Evaluate(Rows, Name, Tokenizer)
        Data["WER"] = Error
        for K, Value in Data.items():
            if abs(Value - float(Summary[K])) > 1e-6 or not math.isfinite(float(Summary[K])):
                raise ValueError((Name, K, Value, Summary[K]))
        DelayText = f"{Data['LAAL']:.4f}" if "LAAL" in Data else ""
        print(f"{Name:18} {Data['BLEU']:7.3f}  {Data['chrF++']:7.3f}  {DelayText:>10}", flush = True)
    print("Расхождений нет")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--official", action = "store_true")
    Parser.add_argument("--example")
    Parser.add_argument("--intervals", action = "store_true")
    Args = Parser.parse_args()
    Rows = ReadRows()
    if Args.example:
        Example(Rows, Args.example)
    else:
        Verify(Rows, Official(Rows) if Args.official else None)
        if Args.intervals:
            Intervals(Rows)
