import argparse

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

Samples = 10000
Seed = 42


def Draw(Labels):
    # Все чтения одного предложения попадают в выборку вместе.
    Keys = [Row["key"] for Row in Labels.values()]
    Values, Index = np.unique(Keys, return_inverse = True)
    Size = len(Values)
    Random = np.random.default_rng(Seed)
    Counts = Random.multinomial(Size, np.full(Size, 1.0 / Size), size = Samples)
    Weights = np.vstack((np.ones(Size), Counts))
    return Index, Weights


def References(Labels, All):
    if not All:
        return [[Row["target"] for Row in Labels.values()]]
    Lists = [[Item["text"] for Item in Row["references"]] for Row in Labels.values()]
    return [[Row[I] if I < len(Row) else None for Row in Lists] for I in range(max(map(len, Lists)))]


def Totals(Data, Index, Weights):
    Groups = np.zeros((Weights.shape[1], len(Data[0])))
    np.add.at(Groups, Index, Data)
    return Weights @ Groups


def Matches(History, Targets, End):
    from instant import Words
    from preview import Common
    # Идём от последнего экрана к первому. Слова справа от первого
    # несовпадения хотя бы раз пропадали и ещё не были устойчивыми.
    Last = Words(History[-1][1])
    Count = len(Last)
    Fixed = [None] * Count
    for Time, Line in reversed(History):
        Count = min(Count, Common(Last, Words(Line)))
        if not Count:
            break
        Fixed[:Count] = [Time] * Count
    def Hit(Length, Limit):
        Phrases = set()
        for Target in Targets:
            Phrases.update(tuple(Target[I:I + Length]) for I in range(len(Target) - Length + 1))
        return int(any(Fixed[I] <= Limit and tuple(Last[I + 1 - Length:I + 1]) in Phrases
                       for I in range(Length - 1, len(Last))))
    return Hit(2, 2.0), Hit(3, End - 0.5)


def Metrics(Labels, Texts, Details, Index, Weights):
    Hypotheses = [Texts[Id] for Id in Labels]
    Results = {}
    Options = [False, True] if all("references" in Label for Label in Labels.values()) else [False]
    for All in Options:
        Targets = References(Labels, All)
        for Name, Method in [("BLEU", BLEU(tokenize = "13a")), ("chrF++", CHRF(word_order = 2))]:
            Parts = Method._extract_corpus_statistics(Hypotheses, Targets)
            Statistics = Totals(Parts, Index, Weights)
            Values = [Method._compute_score_from_stats(Row.tolist()).score for Row in Statistics]
            Results[Name + ("_all" if All else "")] = np.asarray(Values)
    if [Row["id"] for Row in Details] != list(Labels):
        raise ValueError("Разные записи или порядок записей")
    Rows = [[R["LAAL"], R["AL"], R["edits"], R.get("stable3", np.inf) <= 2,
             R["before_end"], R["before_half"], R["final_words"], *R["matches"], 1] for R in Details]
    Lag, Average, Edits, Two, Before, Half, Length, Pair, Triple, N = Totals(Rows, Index, Weights).T
    Results.update({"LAAL": Lag / N, "AL": Average / N, "mean_edits_all": Edits / N,
                    "stable3_pct": 100 * Two / N, "readable": 100 * Before / Length,
                    "readable_half": 100 * Half / Length, "pair_by_2_pct": 100 * Pair / N,
                    "triple_before_half_pct": 100 * Triple / N})
    return Results


def Boundaries(Split, Versions):
    from audit_speech import Factory, Measure, Verify
    from instant import Words
    from quality import Events
    from corpus import Read
    from replay import Inputs, Reports

    Plan = Read(Reports / "decision.json")
    Labels = Inputs(Split)[0]
    Index, Weights = Draw(Labels)
    Series = {}
    for Name in Versions:
        Choice = Plan["versions"][Split][Name]
        Keys, Data, Source = Inputs(Split, Choice["input"])
        if Keys != Labels:
            raise ValueError("Разные эталоны")
        Records = Verify(Plan, Split, Choice, Keys, Data, Source)
        Expected, Texts, Details = Measure(Labels, Records, Choice["draft"], Data)
        Expected["stable3_pct"] = 100 * Expected["within_2"] / len(Keys)
        for Row in Details:
            Id = Row["id"]
            Entry = Labels[Id]
            Targets = [Words(Entry["target"])]
            if "references" in Entry:
                Targets = [Words(Ref["text"]) for Ref in Entry["references"]]
            History = Events(Records[Id], Factory(Choice["draft"])())
            Row["matches"] = Matches(History, Targets, Row["duration"])
        for I, Key in enumerate(["pair_by_2_pct", "triple_before_half_pct"]):
            Expected[Key] = 100 * sum(Row["matches"][I] for Row in Details) / len(Keys)
        Values = Metrics(Labels, Texts, Details, Index, Weights)
        for Metric, Estimates in Values.items():
            if not np.all(np.isfinite(Estimates)) or abs(Estimates[0] - Expected[Metric]) > 1e-6:
                raise ValueError((Split, Name, Metric, Estimates[0], Expected[Metric]))
        Series[Name] = Values
    for Name in Versions:
        if Name != "v6":
            Series["v6 - " + Name] = {K: V - Series[Name][K] for K, V in Series["v6"].items()}
    Output = []
    for Name, Results in Series.items():
        for Metric, Values in Results.items():
            Low, High = np.quantile(Values[1:], [0.025, 0.975])
            Output.append({"split": Split, "version": Name, "metric": Metric, "value": float(Values[0]),
                           "low": float(Low), "high": float(High), "groups": Weights.shape[1],
                           "recordings": len(Labels), "draws": Samples, "seed": Seed})
    return Output


def Study():
    Rows = []
    for Split in ("test", "audit", "tatoeba"):
        Versions = ["v5", "v6"]
        if Split != "tatoeba":
            Versions.extend(["wait", "local"])
        Rows.extend(Boundaries(Split, Versions))
    return Rows


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--main", choices = ["test", "audit", "tatoeba"])
    Args = Parser.parse_args()
    if Args.main:
        Rows = Boundaries(Args.main, ["v5", "v6"])
    else:
        from corpus import Save
        from replay import Reports, WriteTable
        Rows = Study()
        WriteTable(Reports / "uncertainty.csv", Rows)
        Save(Reports / "uncertainty.json", Rows)
    for Row in Rows:
        if Row["version"] == "v6 - v5":
            print(Row["split"], Row["metric"], *(round(Row[K], 4) for K in ("value", "low", "high")), flush = True)
