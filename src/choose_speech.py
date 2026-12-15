import argparse
import csv
from functools import partial

from corpus import Hash, Read, Results, Save
from draft import Draft
from draft_study import Candidates, Check, LoadDev
from replay import Reports, Run, WriteTable

Budgets = [1.32, 1.42, 1.55, 1.65, 1.74]


def Key(Row):
    return Row["model"], Row["mode"], Row["input"]


def Value(Row):
    return Row["BLEU"] + 0.25 * Row["chrF++"] - 2 * Row["LAAL"]


def Original():
    return Read(Results / "instant-dev" / "both-strip-103" / "summary.json")


def ReadRuns(Confirm):
    Rows = []
    Paths = sorted((Reports / "dev").glob("*/*/summary.json"))
    for File in Paths:
        for Row in Read(File):
            if Row["mode"].split("-")[0].removeprefix("burst") in ("wait", "local"):
                continue
            if (Row["tag"].startswith("confirm-")) != Confirm:
                continue
            if Row["mode"] in ("legacy", "offline") or Row["empty"] or Row["early"] < 0.98 * Row["n"]:
                continue
            Rows.append(Row)
    return Rows


def CandidatesByBudget(Table):
    Pool = {}
    for R in Table:
        K = Key(R)
        if K not in Pool or R["tag"] < Pool[K]["tag"]:
            Pool[K] = R
    Chosen = {}
    for Bound in Budgets:
        Options = [R for R in Pool.values() if R["LAAL"] <= Bound]
        if Options:
            Winner = max(Options, key = lambda R: (R["BLEU"], R["chrF++"], -R["LAAL"]))
            Chosen[Key(Winner)] = Winner
    OriginalScore = Original()
    Feasible = [R for R in Pool.values() if R["LAAL"] <= OriginalScore["LAAL"]]
    if Feasible:
        for Rank in [Value, lambda X: X["chrF++"]]:
            Winner = max(Feasible, key = Rank)
            Chosen[Key(Winner)] = Winner
    for Input in sorted(set(R["input"] for R in Feasible)):
        Best = max((R for R in Feasible if R["input"] == Input), key = Value)
        Chosen[Key(Best)] = Best
    return list(Chosen.values())


def CompareViews(Table):
    Measurements = []
    for Row in Table:
        Rows = LoadDev(Row["model"], Row["tag"], Row["mode"])
        Display = Check(Rows, partial(Draft, 0.50, 0.35, 0.98))
        Measurements.append({"model": Row["model"], "mode": Row["mode"], "input": Row["input"], **Display})
    return Measurements


def Alternative(Table, Views):
    Before = Original()
    Feasible = [Row for Row in Table if Row["LAAL"] <= Before["LAAL"]]
    if not Feasible:
        raise ValueError("Нет кандидатов с такой задержкой")
    Metrics = {Key(Item): Item for Item in Views}
    def Balance(Row):
        return Value(Row) - 0.5 * ScreenValue(Metrics[Key(Row)])
    for Margin in [0.25, 0.0, -0.15, -0.5]:
        Choices = [Row for Row in Feasible if Row["BLEU"] >= Before["BLEU"] + Margin and
                   Row["chrF++"] >= Before["chrF++"] - 0.15]
        if Choices:
            Target = max(Choices, key = Value)
            Nearby = [Row for Row in Choices if Row["BLEU"] >= Target["BLEU"] - 0.3]
            return max(Nearby, key = Balance)
    return max(Feasible, key = Balance)


def Confirm():
    Table = ReadRuns(False)
    Candidates = CandidatesByBudget(Table)
    if not Candidates:
        raise ValueError("Не запускали сравнение на dev")
    for Row in Candidates:
        Mode = Row["mode"]
        Input = Row["input"]
        Tag = "confirm-" + (Input + "-" if Input else "") + Mode
        Run("dev", Row["model"], [Mode], Tag, Input)


def ShortList():
    Table = ReadRuns(False)
    if not Table:
        raise ValueError("Нет данных")
    WriteTable(Reports / "candidates.csv", Table)
    Chosen = CandidatesByBudget(Table)
    for Row in Chosen:
        print(Row["model"], Row["tag"], Row["mode"], round(Row["BLEU"], 3),
              round(Row["chrF++"], 3), round(Row["LAAL"], 3))
    Top = ReadRuns(True)
    if Top:
        Valid = {Key(Row) for Row in Chosen}
        Finalists = [Row for Row in Top if Key(Row) in Valid]
        if len(Valid) != len(Finalists):
            print("Повторная проверка не завершена")
            return
        Views = CompareViews(Finalists)
        Best = Alternative(Finalists, Views)
        Report = {"screened": Chosen, "checked": Finalists, "views": Views, "selected": Best, "budget": Budgets,
                  "data": Hash(Table), "count": len(Table)}
        Save(Reports / "finalists.json", Report)
        WriteTable(Reports / "finalists.csv", Finalists)
        WriteTable(Reports / "readers.csv", Views)
        print("Проверено", len(Finalists), "из", len(Table))
        print("Выбрано", Best)
        return Best


def ScreenValue(Row):
    return (Row["edits"] + 0.16 * Row["exposure"] + 0.7 * Row["mean_show1"] +
            0.9 * Row["mean_show3"] + 0.5 * Row["mean_stable3"] +
            0.30 * Row["mean_show5"] - 0.45 * Row["correct_start"])


def Screen(Choice):
    Model = Choice["model"]
    Tag = Choice["tag"]
    Mode = Choice["mode"]
    Folder = Results / "draft" / f"{Model}-{Tag}-{Mode}"
    Study = Read(Folder / "settings.json")
    if Candidates() != Study["candidates"]:
        raise ValueError("Изменились пороги показа")
    with (Folder / "scores.csv").open("r", encoding = "utf-8-sig", newline = "") as Table:
        Rows = []
        for Item in csv.DictReader(Table):
            Values = {K: float(V) for K, V in Item.items() if K != "view"}
            Rows.append({"view": Item["view"], **Values})
    Eligible = []
    for A, B, C in [(0.65, 1.29, 2.89), (0.65, 1.45, 2.89), (0.81, 1.45, 3.21)]:
        Eligible = [Row for Row in Rows if Row["show1"] <= A and Row["show3"] <= B and Row["show5"] <= C]
        if Eligible:
            break
    Early = [Row for Row in Eligible if Row["stable3"] <= 1.93 and Row["stable5"] <= 2.89]
    Eligible = Early if Early else Eligible
    Winner = min(Eligible if Eligible else Rows, key = ScreenValue)
    Draft = "fluent"
    if Winner["view"] != "v5":
        Draft = Study["candidates"][int(Winner["view"]) - 1]
    return {"draft": Draft, "metrics": Winner, "eligible": [R["view"] for R in Eligible], "source": Study["data"]}


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--confirm", action = "store_true")
    Parser.add_argument("--preview", action = "store_true")
    Args = Parser.parse_args()
    if Args.confirm:
        Confirm()
    Choice = ShortList()
    if Args.preview:
        if not Choice:
            raise ValueError("Сначала завершите повторное сравнение")
        from draft_study import Search
        Search(Choice["model"], Choice["tag"], Choice["mode"])
        Study = Screen(Choice)
        Save(Reports / "view.json", Study)
        print(Study["draft"], Study["metrics"])
