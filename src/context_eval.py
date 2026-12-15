import argparse
from itertools import product

from context_turn import Adaptive
from corpus import FilesHash, Read, Results, Save
from replay import WriteTable
from speech_eval import Compare, Cost


def Trials():
    Plan = {}
    for Fast, Gap, Width, Limit, MaxNoise, Minimum in product([280, 320], [520, 600, 680], [12], [0.2, 0.4], [2, 4], [160, 240]):
        Name = f"{Fast}-{Gap}-{Width}-{int(100 * Limit)}-{MaxNoise}-{Minimum}"
        Plan[Name] = [Fast, Gap, 1.10, Width, Limit, 840, MaxNoise, Minimum]
    return Plan


def Run(Split):
    Decision = Results / "context8-choice.json"
    Sources = FilesHash(["speech_eval.py", "speech_data.py", "turn_eval.py", "speech_turns.py", "turn_data.py",
                         "context_turn.py", "context_eval.py", "gain.py"])
    if Split == "dev":
        Variants = Trials()
        Table = Compare(Split, Variants, Adaptive, 6)
        Costs = {Mode: Cost(Mode, Table) for Mode in Variants}
        Eligible = []
        for Name in Variants:
            Rows = {Row["condition"]: Row for Row in Table if Row["mode"] == Name}
            if Rows["1000"]["extra"] <= 14 and Rows["1000"]["missed"] <= 2:
                Eligible.append(Name)
        Best = min(Eligible if Eligible else Variants, key = Costs.get)
        Save(Decision, {"sources": Sources, "dev": Best, "limits": Variants[Best], "gain": 6,
                        "loss": Costs, "eligible": Eligible})
        print(Best, Variants[Best], Costs[Best], len(Eligible))
    else:
        Plan = Read(Decision)
        if Plan["sources"] != Sources:
            raise ValueError("Изменились условия")
        Table = Compare(Split, {"context": Plan["limits"]}, Adaptive, Plan["gain"])
    WriteTable(Results / f"context8-turns-{Split}.csv", Table)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Run(Parser.parse_args().split)
