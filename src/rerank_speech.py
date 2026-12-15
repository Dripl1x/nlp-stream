import argparse
import time

import sacrebleu

from consensus import Agreement
from corpus import Check, FilesHash, Hash, Read, Results, Save
from replay import Inputs, Provenance, Translate, WriteTable
from quality import Translation


def Output(Decoder, Texts):
    Pairs = [(Text, "") for Text in Texts]
    Answers = Decoder.Batch(Pairs, True)
    Values = []
    for Answer in Answers:
        if len(Answer.Options) != 8:
            raise ValueError("Ожидалось восемь переводов")
        Scores = list(Answer.Part.scores)
        Values.append({"options": [" ".join(W) for W in Answer.Options], "scores": Scores,
                       "length": Answer.Lengths, "common": Agreement(Answer.Options)})
    return Values


def Candidates(Folder, Keys, English, Model, Device):
    Groups = [(Folder / f"part-{I:04}.json", Keys[I:I + 16]) for I in range(0, len(Keys), 16)]
    Todo = [(File, Batch) for File, Batch in Groups if not File.is_file()]
    if Todo:
        Decoder = Translate(Model, Beam = 8, Device = Device)
        Start = time.monotonic()
        Total = sum(len(Batch) for File, Batch in Todo)
        Count = 0
        for File, Batch in Todo:
            Answers = Output(Decoder, [English[Id] for Id in Batch])
            Save(File, dict(zip(Batch, Answers)))
            Count += len(Batch)
            Elapsed = time.monotonic() - Start
            print(f"{Model} {Count}/{Total}   {Count / Total:.1%}   {Count / Elapsed:.2f} зап./с   Осталось {Elapsed * (Total - Count) / Count:.0f} c", flush = True)
    Hypotheses = {}
    for File, Batch in Groups:
        Hypotheses.update(Read(File))
    return Hypotheses


def Choose(Row, Words, Common):
    Scores = [S + Words * L + Common * C for S, L, C in zip(Row["scores"], Row["length"], Row["common"])]
    return Row["options"][Scores.index(max(Scores))]


def Oracle(Row, Target):
    def Score(Text):
        return sacrebleu.sentence_chrf(Text, [Target], word_order = 2).score
    return max(Row["options"], key = Score)


def Compare(Model, Device):
    Folder = Results / "rerank-dev" / Device / Model
    Labels, Audio, English = Inputs("dev")
    Keys = sorted(Labels, key = lambda Id: len(English[Id]))
    Check(Folder, {"device": Device, "model": Model, "ids": Keys, "source": Hash(English),
                   "beam": 8, "batch": 16, "files": Provenance(Model, ["offline"]),
                   "script": FilesHash(["rerank_speech.py"])})
    CandidatesById = Candidates(Folder, Keys, English, Model, Device)
    Methods = [(0, 0), (0.01, 0.3), (0.02, 0.6), (0.02, 0), (0, 0.6), (0.03, 0.6),
               (0.04, 0.6), (0.02, 1.2), (0, 1.2), (0.04, 1.2)]
    Table = []
    for Word, Weight in Methods:
        Hypotheses = {Id: Choose(Row, Word, Weight) for Id, Row in CandidatesById.items()}
        Scores = Translation(Labels, Hypotheses)
        Table.append({"device": Device, "model": Model, "length": Word, "agreement": Weight, **Scores})
    WithAnswers = {Id: Oracle(Row, Labels[Id]["target"]) for Id, Row in CandidatesById.items()}
    Table.append({"device": Device, "model": Model, "length": "reference", "agreement": "", **Translation(Labels, WithAnswers)})
    WriteTable(Folder / "scores.csv", Table)
    for Row in Table:
        print(Model, Device, Row["length"], Row["agreement"], round(Row["BLEU"], 3), round(Row["chrF++"], 3), flush = True)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--models", nargs = "+", default = ["base", "full100", "mixed100"])
    Parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cpu")
    Args = Parser.parse_args()
    for Name in Args.models:
        Compare(Name, Args.device)
