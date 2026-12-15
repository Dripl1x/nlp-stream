import argparse
import json
import statistics
import time
import zipfile
from pathlib import Path

import ctranslate2
import sacrebleu
import sentencepiece

Root = Path(__file__).resolve().parent
Data = Root / "data" / "fleurs"
Rate = 16000
Tokenizer = sentencepiece.SentencePieceProcessor(model_file = str(Root / "models" / "latency.model"))


def Files(Split):
    if Split == "test":
        Archive = zipfile.ZipFile(Data.parent / "evaluation_data_ids.zip")
        Ids = Archive.read("evaluation_data_ids/s2tt_fleurs_ids/test_fleurs_eng-rus.ids").decode().splitlines()
        Archive.close()
        if len(Ids) != 636 or len(set(Ids)) != 636:
            raise ValueError("Ожидалось 636 записей")
        return Ids
    Rows = (Data / "en_us_dev.tsv").read_text(encoding = "utf-8").splitlines()
    return [Line.split("\t")[1][:-4] for Line in Rows]


def References(Split):
    English = {}
    Russian = {}
    for Name, Rows in [("en_us", English), ("ru_ru", Russian)]:
        File = Data / f"{Name}_{Split}.tsv"
        for Line in File.read_text(encoding = "utf-8").splitlines():
            Key, AudioName, Text = Line.split("\t")[:3]
            if Name == "en_us":
                Rows[AudioName[:-4]] = Key
            else:
                Rows[Key] = Text
    return {Id: Russian[English[Id]] for Id in Files(Split)}


def Save(Path, Value):
    Temporary = Path.with_suffix(".partial")
    Temporary.write_text(json.dumps(Value, ensure_ascii = False), encoding = "utf-8")
    Temporary.replace(Path)


def Lag(Times, Duration, Length):
    Values = []
    for Index, Moment in enumerate(Times):
        Values.append(Moment - Index * Duration / Length)
        if Moment >= Duration:
            break
    if not Values:
        return Duration
    return statistics.mean(Values)


def Scores(Folder, Split, Ids):
    Targets = References(Split)
    Predictions = []
    Ref = []
    Al = []
    Laal = []
    Early = 0
    First = []
    for Id in Ids:
        Row = json.loads((Folder / f"{Id}.json").read_text(encoding = "utf-8"))
        Text = ""
        Times = []
        Duration = Row["length"] / Rate
        for Position, Segment in Row["events"]:
            Text = (Text + " " + Segment).strip()
            Times.extend([Position / Rate] * len(Tokenizer.encode(Segment)))
        if len(Times) != len(Tokenizer.encode(Text)):
            raise ValueError(Id)
        Predictions.append(Text)
        Ref.append(Targets[Id])
        Length = len(Tokenizer.encode(Ref[-1]))
        Al.append(Lag(Times, Duration, Length))
        Laal.append(Lag(Times, Duration, max(Length, len(Times))))
        if Times:
            First.append(Times[0])
            if Times[0] < Duration:
                Early += 1
        else:
            First.append(Duration)
    Bleu = sacrebleu.corpus_bleu(Predictions, [Ref], tokenize = "13a").score
    Chrf = sacrebleu.corpus_chrf(Predictions, [Ref], word_order = 2).score
    Summary = {"n": len(Ids), "BLEU": Bleu, "chrF++": Chrf, "AL": statistics.mean(Al),
               "LAAL": statistics.mean(Laal), "early": Early, "first": statistics.median(First)}
    Save(Folder / "summary.json", Summary)
    print(Summary, flush = True)
    return Summary


class Translate:
    def __init__(self, Name, Threads):
        Folder = Root / "models" / Name
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "source.spm"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "target.spm"))
        self.Model = ctranslate2.Translator(str(Folder), device = "cpu", compute_type = "int8",
                                           inter_threads = 1, intra_threads = Threads)
        self.Tag = []
        if Name == "large":
            self.Tag = [">>rus<<"]

    def Batch(self, Requests, Beam, Alternatives = 1):
        Inputs = []
        Prefixes = []
        for Text, Prefix in Requests:
            Inputs.append(self.Tag + self.Source.encode(Text, out_type = str) + ["</s>"])
            Prefixes.append(self.Target.encode(Prefix, out_type = str))
        Limit = min(192, max(len(Tokens) for Tokens in Inputs) * 2 + 12)
        Limit = max(Limit, max(len(Tokens) for Tokens in Prefixes) + 10)
        Response = self.Model.translate_batch(Inputs, target_prefix = Prefixes, beam_size = Beam,
                                              num_hypotheses = Alternatives,
                                              max_decoding_length = Limit, disable_unk = True,
                                              no_repeat_ngram_size = 5)
        Results = []
        for Part, Prefix in zip(Response, Prefixes):
            Tokens = Part.hypotheses[0]
            if Tokens[:len(Prefix)] != Prefix:
                raise ValueError("Нарушена фиксация перевода")
            Candidates = []
            for Hypothesis in Part.hypotheses:
                Candidates.append(self.Target.decode(Hypothesis[len(Prefix):]).strip())
            Results.append(Candidates)
        return Results


class Policy:
    def __init__(self, Args):
        self.Args = Args
        self.Prefix = ""
        self.Events = []
        self.Source = ""
        self.Next = Args.start * 5120 + 160

    def Request(self, Position, Source, Final):
        if not Final:
            if self.Args.offline:
                return False
            if Position < self.Next:
                return False
            if len(Source.split()) < 2:
                return False
            if Source == self.Source:
                return False
            self.Next = Position + self.Args.step * 5120
        self.Source = Source
        return True

    def Publish(self, Position, Candidates, Final):
        Text = Candidates[0]
        if not Final:
            Words = Text.split()
            Keep = len(Words) - self.Args.hold
            if self.Args.agree:
                Other = Candidates[1].split()
                Shared = 0
                for Left, Right in zip(Words, Other):
                    if Left.rstrip(".,!?;:") != Right.rstrip(".,!?;:"):
                        break
                    Shared += 1
                Keep = min(Keep, max(Shared, Keep - 1))
                if self.Source.endswith((".", "!", "?", ",")):
                    Keep = min(Shared, len(Words))
            if Keep < 1:
                return
            Text = " ".join(Words[:Keep]).rstrip(",.!?;:…-— ")
        if not Text:
            return
        self.Events.append([Position, Text])
        self.Prefix = (self.Prefix + " " + Text).strip()


def Run(Translator, Rows, Args):
    Policies = [Policy(Args) for Row in Rows]
    Indices = [0] * len(Rows)
    while True:
        Waiting = []
        for Index, (PolicyState, Row) in enumerate(zip(Policies, Rows)):
            Trace = Row["trace"]
            while Indices[Index] < len(Trace):
                Position, Text = Trace[Indices[Index]]
                Indices[Index] += 1
                Final = Position == Row["length"]
                if PolicyState.Request(Position, Text, Final):
                    Waiting.append((Index, Position, Final))
                    break
        if not Waiting:
            break
        for Ending in [False, True]:
            Group = [(Index, Pos) for Index, Pos, Final in Waiting if Final == Ending]
            if not Group:
                continue
            Beam = Args.beam
            if Ending:
                Beam = Args.final
            Requests = [(Policies[I].Source, Policies[I].Prefix) for I, Pos in Group]
            Alternatives = 1
            if Args.agree and not Ending:
                Alternatives = 2
            Answers = Translator.Batch(Requests, Beam, Alternatives)
            for (Index, Position), Answer in zip(Group, Answers):
                Policies[Index].Publish(Position, Answer, Ending)
    return [PolicyState.Events for PolicyState in Policies]


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--count", type = int, default = 0)
    Parser.add_argument("--model", default = "large")
    Parser.add_argument("--threads", type = int, default = 3)
    Parser.add_argument("--batch", type = int, default = 24)
    Parser.add_argument("--context", type = int, default = 320)
    Parser.add_argument("--start", type = int, default = 5)
    Parser.add_argument("--step", type = int, default = 4)
    Parser.add_argument("--hold", type = int, default = 1)
    Parser.add_argument("--beam", type = int, default = 1)
    Parser.add_argument("--final", type = int, default = 3)
    Parser.add_argument("--agree", action = "store_true")
    Parser.add_argument("--offline", action = "store_true")
    Args = Parser.parse_args()
    Ids = Files(Args.split)
    if Args.count > 0:
        Ids = Ids[:Args.count]
    Source = Root / "results" / f"speech-{Args.split}-{Args.context}"
    Name = f"{Args.split}-{len(Ids)}-{Args.model}-{Args.context}-{Args.start}-{Args.step}-{Args.hold}-{Args.beam}-{Args.final}"
    if Args.agree:
        Name += "-agree"
    if Args.offline:
        Name += "-offline"
    Folder = Root / "results" / Name
    Folder.mkdir(exist_ok = True, parents = True)
    Save(Folder / "settings.json", vars(Args))
    Todo = [Id for Id in Ids if not (Folder / f"{Id}.json").exists()]
    if Todo:
        Translator = Translate(Args.model, Args.threads)
        Start = time.monotonic()
        for Index in range(0, len(Todo), Args.batch):
            Batch = Todo[Index:Index + Args.batch]
            Rows = [json.loads((Source / f"{Id}.json").read_text(encoding = "utf-8")) for Id in Batch]
            Groups = Run(Translator, Rows, Args)
            for Id, Row, Events in zip(Batch, Rows, Groups):
                Save(Folder / f"{Id}.json", {"length": Row["length"], "events": Events})
            Done = Index + len(Batch)
            Elapsed = time.monotonic() - Start
            Left = Elapsed * (len(Todo) - Done) / Done
            print(f"{Name}   {Done}/{len(Todo)}   {100 * Done / len(Todo):.1f}%   {Elapsed:.1f} с   {Done / Elapsed:.2f} зап./с   Осталось {Left:.0f} с", flush = True)
    Scores(Folder, Args.split, Ids)


if __name__ == "__main__":
    Main()
