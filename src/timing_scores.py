import statistics

import sacrebleu

from corpus import Corpus
from instant import Words
from preview import Common
from smooth_scores import Aggregate, Reader


def CheckOrder(Row, Begin):
    if Row["available"] < Row["detected"] or Row["detected"] < Begin:
        raise ValueError("Нарушена последовательность обработки записи")
    for K in ("events", "fixed"):
        Entries = Row[K]
        if not Entries or Entries[-1][1] != Row["final"]:
            raise ValueError("Разные конечные переводы")
        if any(T < Begin or T > Row["available"] for T, Line in Entries):
            raise ValueError("Показ вне дорожки")
        if any(A[0] >= B[0] for A, B in zip(Entries, Entries[1:])):
            raise ValueError("Нарушен порядок показа")
    if any(not B[1].startswith(A[1]) for A, B in zip(Row["fixed"], Row["fixed"][1:])):
        raise ValueError("Изменилось подтверждённое слово")
    Times = sorted(set(T for K in ("events", "fixed") for T, Line in Row[K]))
    Published = dict(Row["fixed"])
    Visible = dict(Row["events"])
    Current = ""
    Fixed = ""
    for T in Times:
        Current = Visible.get(T, Current)
        Fixed = Published.get(T, Fixed)
        Draft = Current[len(Fixed):]
        if not Current.startswith(Fixed) or len(Draft.split()) > 3 or any(C.isdigit() for C in Draft):
            raise ValueError("Нарушено правило показа")


def Heard(Events, End):
    Times = []
    Previous = []
    for T, Text in Events:
        Current = Words(Text)
        Same = Common(Previous, Current)
        Times = Times[:Same] + [T] * (len(Current) - Same)
        Previous = Current
    return {"final_words": len(Times), "before_end": sum(T < End for T in Times),
            "before_half": sum(T <= End - 0.5 for T in Times)}


def Fractions(Rows):
    Totals = {Key: sum(Row[Key] for Row in Rows) for Key in ("final_words", "before_end", "before_half")}
    Denominator = max(1, Totals["final_words"])
    Totals["readable"] = 100 * Totals["before_end"] / Denominator
    Totals["readable_half"] = 100 * Totals["before_half"] / Denominator
    return Totals


def Review(Trial):
    Labels = Corpus("dev")
    Sentences = Trial["sentences"]
    History = Trial["rows"]
    if len(History) != len(Sentences):
        raise ValueError(f"Вместо {len(Sentences)} фраз выделено {len(History)}")
    Rows = []
    Ends = []
    Last = []
    Preview1 = []
    Preview3 = []
    Early = 0
    Pred = []
    Refs = []
    for (Id, Start, End), Row in zip(Sentences, History):
        if not End <= Row["detected"] <= End + 1 or not Row["events"]:
            raise ValueError(f"Ошибка разбиения для {Id}")
        CheckOrder(Row, Start)
        Row.update({"id": Id, "start": Start, "end": End})
        Values = Reader([(T - Start, Text) for T, Text in Row["events"]])
        Values.update(Heard(Row["events"], End))
        Rows.append(Values)
        Early += int(Values["show1"] < End - Start)
        Last.append(Values["stable_end"] - (End - Start))
        Ends.append(Row["available"] - End)
        Pred.append(Row["final"])
        Refs.append(Labels[Id]["target"])
        for K, Items in [(1, Preview1), (3, Preview3)]:
            if len(Words(Row["final"])) < K:
                continue
            for T, Text in Row["events"]:
                if len(Words(Text)) >= K:
                    Items.append(int(Common(Words(Text), Words(Row["final"])) >= K))
                    break
    Scores = {**Trial["runtime"], **Aggregate(Rows), **Fractions(Rows)}
    Scores["early"] = Early
    Scores["unchanged3"] = sum(Row["show3"] == Row["stable3"] for Row in Rows if "stable3" in Row)
    Scores["within_2"] = sum(Row.get("stable3", float("inf")) <= 2 for Row in Rows)
    Scores["finish"] = statistics.median(Ends)
    Scores["last_word"] = statistics.median(Last)
    Scores["first_correct"] = statistics.mean(Preview1)
    Scores["first3_correct"] = statistics.mean(Preview3)
    Scores["BLEU"] = sacrebleu.corpus_bleu(Pred, [Refs], tokenize = "13a").score
    Scores["chrF++"] = sacrebleu.corpus_chrf(Pred, [Refs], word_order = 2).score
    return Scores


def Average(Table):
    Results = []
    for Name in ["v5", "v6"]:
        Data = [Row for Row in Table if Row["name"] == Name]
        Stats = {K: statistics.mean(Row[K] for Row in Data) for K in Data[0] if K not in ("name", "run")}
        Results.append({"name": Name, "runs": len(Data), **Stats})
    return Results
