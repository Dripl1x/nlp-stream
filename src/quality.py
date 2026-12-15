from functools import lru_cache
from statistics import mean, median

import numpy as np
import sacrebleu

from commit import Lag, Rate, Tokenizer
from fluent import Fluent
from instant import Words
from preview import Common
from smooth_scores import Aggregate, Reader, Screen


@lru_cache(maxsize = 65536)
def Tokens(Value):
    return tuple(Tokenizer.encode(Value))


def Translation(Labels, Hypotheses):
    Pred = [Hypotheses[Id] for Id in Labels]
    Targets = [Row["target"] for Row in Labels.values()]
    Scores = {"n": len(Labels), "unique": len({Row["key"] for Row in Labels.values()}),
              "BLEU": sacrebleu.corpus_bleu(Pred, [Targets], tokenize = "13a").score,
              "chrF++": sacrebleu.corpus_chrf(Pred, [Targets], word_order = 2).score}
    if all("references" in Row for Row in Labels.values()):
        Columns = []
        Groups = [Row["references"] for Row in Labels.values()]
        for I in range(max(map(len, Groups))):
            Column = []
            for References in Groups:
                Reference = None
                if I < len(References):
                    Reference = References[I]["text"]
                Column.append(Reference)
            Columns.append(Column)
        Scores["BLEU_all"] = sacrebleu.corpus_bleu(Pred, Columns, tokenize = "13a").score
        Scores["chrF++_all"] = sacrebleu.corpus_chrf(Pred, Columns, word_order = 2).score
    return Scores


def Times(Record):
    Duration = Record["length"] / Rate
    Output = ""
    Stamps = []
    Previous = 0
    for Position, Segment in Record["events"]:
        if Position < Previous or Position > Record["length"]:
            raise ValueError("Нарушена последовательность выпуска")
        Output = (Output + " " + Segment).strip()
        Stamps.extend([Position / Rate] * len(Tokens(Segment)))
        Previous = Position
    Corrected = 0
    if len(Stamps) != len(Tokens(Output)):
        Corrected = 1
        Output = ""
        Stamps = []
        Previous = ()
        for Position, Segment in Record["events"]:
            Output = (Output + " " + Segment).strip()
            Current = Tokens(Output)
            Kept = Common(Previous, Current)
            Stamps = Stamps[:Kept] + [Position / Rate] * (len(Current) - Kept)
            Previous = Current
    return Output, Stamps, Duration, Corrected


def Evaluate(Labels, Rows):
    if list(Labels) != list(Rows):
        raise ValueError("Не совпадают списки записей")
    Output = {}
    Al = []
    Laal = []
    First = []
    Early = 0
    Joins = 0
    NoText = 0
    for Id, Record in Rows.items():
        Text, Stamps, Duration, Repaired = Times(Record)
        Joins += Repaired
        Target = Labels[Id]["target"]
        Length = len(Tokens(Target))
        Al.append(Lag(Stamps, Duration, Length))
        Laal.append(Lag(Stamps, Duration, max(Length, len(Stamps))))
        if Stamps:
            First.append(Stamps[0])
            Early += int(Stamps[0] < Duration)
        else:
            First.append(Duration)
            NoText += 1
        Output[Id] = Text
    Scores = Translation(Labels, Output)
    Scores["AL"] = mean(Al)
    Scores["LAAL"] = mean(Laal)
    Scores["early"] = Early
    Scores["first"] = median(First)
    Scores["empty"] = NoText
    Scores["joins"] = Joins
    return Scores


def Events(Record, View):
    if Record["events"] and Record["steps"]:
        return Screen(Record, View)
    if Record["events"]:
        raise ValueError("Нет истории показа")
    return [(Record["length"] / Rate, "")]


def ScreenScores(Rows, Factory = Fluent):
    Values = []
    Late = []
    Exposure = []
    for Id, Record in Rows.items():
        Frames = Events(Record, Factory())
        if not Words(Frames[-1][1]):
            continue
        Row = Reader(Frames)
        Values.append(Row)
        Late.append(Row["stable_end"] - Record["length"] / Rate)
        Exposure.append(Row["exposure"])
    Summary = Aggregate(Values)
    Summary["p90_exposure"] = round(float(np.quantile(Exposure, 0.9)), 4)
    Summary["stable_last"] = round(float(median(Late)), 4)
    Summary["displayed"] = len(Values)
    return Summary
