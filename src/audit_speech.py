import argparse
import re
from collections import Counter
from functools import partial
from statistics import mean, median

from captions import Format
from commit import Lag
from corpus import Corpus, Digest, FilesHash, Hash, Read, Results, Save, Traces
from draft import Draft
from draft_study import Check, LoadDev
from fluent import Fluent
from instant import Words
from leading import Amount, Padding
from quality import Evaluate, Events, Times, Tokens, Translation
from replay import Inputs, Load, PathFor, Reports, WriteTable
from smooth_scores import Reader
from timing_scores import Fractions, Heard


def AsrWords(Text):
    return re.findall(r"[a-z0-9]+", Text.lower())


def EditCount(Source, Target):
    Previous = list(range(len(Target) + 1))
    for I, A in enumerate(Source, 1):
        Row = [I]
        for J, B in enumerate(Target, 1):
            Row.append(min(Row[-1] + 1, Previous[J] + 1, Previous[J - 1] + int(A != B)))
        Previous = Row
    return Previous[-1]


def Recognition(Labels, Traces):
    Mistakes = 0
    Total = 0
    Empty = 0
    for Id, Row in Labels.items():
        Record = Traces[Id]
        Position, Text = Record["trace"][-1]
        if Position != Record["length"]:
            raise ValueError(f"Нет последнего отсчёта для {Id}")
        Source = AsrWords(Row["source"])
        Tokens = AsrWords(Text)
        Mistakes += EditCount(Source, Tokens)
        Total += len(Source)
        Empty += int(not Tokens)
    return {"WER": 100 * Mistakes / Total, "errors": Mistakes, "reference_words": Total, "blank_asr": Empty}


def Counts(Text):
    return Counter(re.findall(r"\d+", Text))


def Literals(Labels, Predictions):
    Gold = 0
    Output = 0
    Correct = 0
    NameTotal = 0
    NameHits = 0
    for Id, Entry in Labels.items():
        Predicted = Predictions[Id]
        Target = Entry["target"]
        GoldDigits = Counts(Target)
        Digits = Counts(Predicted)
        Gold += GoldDigits.total()
        Output += Digits.total()
        Correct += (GoldDigits & Digits).total()
        Names = Counter(W.casefold() for W in re.findall(r"\b[А-ЯЁ][а-яё]{2,}\b", Target.partition(" ")[-1]))
        NameTotal += Names.total()
        NameHits += (Names & Counter(Words(Predicted))).total()
    return {"digits_ref": Gold, "digits_pred": Output, "digits_hit": Correct,
            "capitals_ref": NameTotal, "capitals_hit": NameHits}


def Factory(View):
    if View == "fluent":
        return Fluent
    return partial(Draft, *View)


def TextOnly(Labels, Hypotheses):
    return {**Translation(Labels, Hypotheses), **Literals(Labels, Hypotheses)}


def Measure(Labels, Data, View, Audio):
    Scores = Evaluate(Labels, Data)
    Preview = Check(Data, Factory(View))
    if Scores["empty"] != Preview["empty"]:
        raise ValueError("Разное число пустых ответов")
    Predictions = {}
    Details = []
    Shown = {}
    for Id, Row in Data.items():
        Pred, Written, Duration, Joins = Times(Row)
        Productions = Events(Row, Factory(View)())
        Visible = Productions[-1][1]
        if Visible != Format(Pred):
            raise ValueError(f"Финальный текст не совпадает с переводом {Id}")
        Trace = Audio[Id]
        Moments = {T for T, Text in Trace["trace"]}
        if Row["length"] != Trace["length"] or any(Step[0] not in Moments for Step in Row["steps"] + Row["events"]):
            raise ValueError(f"Текст опубликован вне расписания {Id}")
        if any(B[0] <= A[0] for A, B in zip(Row["steps"], Row["steps"][1:])):
            raise ValueError(f"Дублированный шаг {Id}")
        LabelLength = len(Tokens(Labels[Id]["target"]))
        Values = {"id": Id, "duration": Duration, "LAAL": Lag(Written, Duration, max(LabelLength, len(Written))),
                  "AL": Lag(Written, Duration, LabelLength), "edits": 0, "erased": 0, "exposure": 0}
        if Words(Visible):
            Values.update(Reader(Productions))
        Values.update(Heard(Productions, Duration))
        Details.append(Values)
        Predictions[Id] = Pred
        Shown[Id] = Visible
    Scores.update(Preview)
    Scores.update(Fractions(Details))
    Scores.update(Literals(Labels, Predictions))
    Scores["screen_BLEU"] = Translation(Labels, Shown)["BLEU"]
    Scores["mean_edits_all"] = mean(R["edits"] for R in Details)
    return Scores, Predictions, Details


def Pairs(Labels, Old, New):
    Suffix = "_all" if "BLEU_all" in Old[0] else ""
    Output = {"n": len(Labels), "unique": len({Row["key"] for Row in Labels.values()})}
    for Name in ["BLEU" + Suffix, "chrF++" + Suffix]:
        Output[Name] = New[0][Name] - Old[0][Name]
    if not Old[2] and not New[2]:
        return Output
    if [R["id"] for R in Old[2]] != list(Labels) or [R["id"] for R in New[2]] != list(Labels):
        raise ValueError("Не все фразы попали в сравнение")
    for Key in ["LAAL", "AL", "edits", "erased", "exposure", "show1", "show3", "stable3", "stable5", "stable_mean"]:
        Deltas = [B[Key] - A[Key] for A, B in zip(Old[2], New[2]) if Key in A and Key in B]
        if Deltas:
            Output[Key] = {"change": mean(Deltas), "paired": len(Deltas), "lower": sum(X < -1e-8 for X in Deltas),
                           "higher": sum(X > 1e-8 for X in Deltas), "same": sum(abs(X) <= 1e-8 for X in Deltas)}
    return Output


def Verify(Plan, Split, Choice, Labels, Audio, Sources):
    Name = Choice["model"]
    Folder = PathFor(Split, Name, Choice["tag"])
    Meta = Read(Folder / "settings.json")
    Key = Name + "/" + Choice["tag"]
    if Meta["decision"] != Digest(Reports / "decision.json") or Meta["code"] != Plan["code"][Key]:
        raise ValueError(f"Изменились условия расчёта {Key}")
    if Meta["inputs"] != Hash([Audio, Sources]) or Meta["references"] != Hash(Labels):
        raise ValueError(f"Не совпали данные для {Key}")
    if [Name, Meta["modes"], Choice["tag"], Meta["alternate"]] not in Plan["runs"][Split]:
        raise ValueError(f"Незапланированный запуск {Key}")
    return Load(Folder, Choice["mode"])


def Breakdown(Labels, Audio, Versions):
    Groups = {}
    Seen = set()
    for Id, Entry in Labels.items():
        Source = AsrWords(Entry["source"])
        Text = AsrWords(Audio[Id]["trace"][-1][1])
        Seconds = Audio[Id]["length"] / 16000
        Group = "short" if Seconds < 5 else "medium" if Seconds < 10 else "long"
        Error = "clean_asr" if Source == Text else "asr_error"
        Groups.setdefault(Group, []).append(Id)
        Groups.setdefault(Error, []).append(Id)
        if Entry["key"] not in Seen:
            Groups.setdefault("one_per_sentence", []).append(Id)
            Seen.add(Entry["key"])
    Results = {}
    for Name in ("v5", "v6"):
        Summary, Predictions, Items = Versions[Name]
        Rows = {Row["id"]: Row for Row in Items}
        Results[Name] = {}
        for Group, Keys in Groups.items():
            Gold = {Id: Labels[Id] for Id in Keys}
            Values = Translation(Gold, Predictions)
            Values["LAAL"] = mean(Rows[Id]["LAAL"] for Id in Keys)
            Values["edits"] = mean(Rows[Id]["edits"] for Id in Keys)
            Times = [Rows[Id]["stable3"] for Id in Keys if "stable3" in Rows[Id]]
            Values["n3"] = len(Times)
            Values["stable3"] = median(Times) if Times else None
            Values["within_2"] = sum(T <= 2 for T in Times)
            Results[Name][Group] = Values
    return Results


def Report(Plan, Split):
    Labels, Audio, Sources = Inputs(Split)
    Common = {}
    InputsByKind = {"": Audio}
    if Split != "ted":
        Common = Recognition(Labels, Audio)
    Versions = Plan["versions"][Split]
    Table = []
    Measurements = {}
    for Label, Choice in Versions.items():
        Kind = Choice.get("input", "")
        if Kind not in InputsByKind:
            NextLabels, Raw, English = Inputs(Split, Kind)
            if English != Sources or NextLabels != Labels:
                raise ValueError("Изменились последние гипотезы распознавателя")
            for Id, Record in Audio.items():
                Later = dict(Raw[Id]["trace"])
                if Raw[Id]["length"] != Record["length"] or Raw[Id]["start"] != Record["start"]:
                    raise ValueError("Изменились временные границы")
                for T, Text in Record["trace"]:
                    if not Amount(Kind, T, T == Record["length"]) and Later[T] != Text:
                        raise ValueError("Изменилось общее распознавание")
            if Kind in Padding:
                Standard = Inputs(Split, "burst")[1]
                for Id, Record in Standard.items():
                    Later = dict(Raw[Id]["trace"])
                    if list(Later) != [T for T, Text in Record["trace"]]:
                        raise ValueError("Изменилось расписание после добавления тишины")
                    for T, Text in Record["trace"]:
                        if not Amount(Kind, T, T == Record["length"]) and Later[T] != Text:
                            raise ValueError("Изменился промежуточный текст вне начала записи")
            InputsByKind[Kind] = Raw
        Current = InputsByKind[Kind]
        Rows = Verify(Plan, Split, Choice, Labels, Current, Sources)
        if Choice["mode"] == "offline":
            Values = TextOnly(Labels, Rows), Rows, []
        else:
            Values = Measure(Labels, Rows, Choice["draft"], Current)
        Measurements[Label] = Values
        Table.append({"split": Split, "version": Label, "model": Choice["model"], "mode": Choice["mode"],
                      **Values[0], **Common})
        print(Split, Label, " ".join(f"{K} {V:.4f}" for K, V in Values[0].items()
                                    if K in ("BLEU", "BLEU_all", "chrF++", "LAAL", "show1", "show3", "stable3", "edits")), flush = True)
    Comparison = {}
    for A, B in Plan["comparisons"][Split]:
        Comparison[B + " - " + A] = Pairs(Labels, Measurements[A], Measurements[B])
    if Split != "ted":
        Comparison["groups"] = Breakdown(Labels, Audio, Measurements)
    return Table, Comparison


def Test():
    Events = [(0.4, "Где они"), (0.8, "Где я живу"), (1.3, "Где я жил"), (1.5, "Где я жил раньше")]
    Values = Heard(Events, 1.5)
    if Values != {"final_words": 4, "before_end": 3, "before_half": 2} or Fractions([Values])["readable"] != 75:
        raise ValueError("Ошибка в подсчёте устойчивых слов")
    Labels = Corpus("dev")
    Audio = Traces("dev", Labels)
    Rows = LoadDev("base", "v5", "legacy")
    Values = Measure(Labels, Rows, "fluent", Audio)
    Expected = Read(Results / "instant-dev" / "both-strip-103" / "summary.json")
    for Key in ["BLEU", "chrF++", "LAAL", "AL"]:
        if abs(Expected[Key] - Values[0][Key]) > 0.000001:
            raise ValueError(Key)
    Parts = Breakdown(Labels, Audio, {"v5": Values, "v6": Values})["v5"]
    if Parts["one_per_sentence"]["n"] != 150:
        raise ValueError("Разные предложения")
    for Keys in [("short", "medium", "long"), ("clean_asr", "asr_error")]:
        if sum(Parts[K]["n"] for K in Keys if K in Parts) != len(Labels):
            raise ValueError(Keys)
    Identical = Pairs(Labels, Values, Values)
    for Key in ("BLEU", "chrF++"):
        if Identical[Key] != 0:
            raise ValueError(Key)
    for Key in ("LAAL", "edits", "show3"):
        if Identical[Key]["same"] != Identical[Key]["paired"]:
            raise ValueError(Key)
    print("Контроль одной версии", Recognition(Labels, Audio), flush = True)
    print(Values[0], flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--check", action = "store_true")
    Args = Parser.parse_args()
    if Args.check:
        Test()
    else:
        Plan = Read(Reports / "decision.json")
        if Plan["scoring"] != FilesHash(list(Plan["scoring"])):
            raise ValueError("Изменился расчёт метрик")
        Table = []
        Differences = {}
        for Split in Plan["runs"]:
            ResultsTable, Difference = Report(Plan, Split)
            Table.extend(ResultsTable)
            Differences[Split] = Difference
        WriteTable(Reports / "comparison.csv", Table)
        Save(Reports / "comparison.json", Table)
        Save(Reports / "differences.json", Differences)
