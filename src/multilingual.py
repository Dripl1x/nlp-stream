"""Sentence boundaries, prefix agreement and Chinese repetition control for QuickMT."""

import json
import re
from collections import defaultdict
from copy import copy
from functools import lru_cache
from pathlib import Path

import ctranslate2
import sentencepiece

Revisions = {
    "de": "3a8051ab98fd7d24480e2b3e747edb03f87152af",
    "it": "bf1a04b162741cf5fd66d274672f5f0b6e51348c",
    "zh": "f48b69e53866b717607b59f94350e9aae3ed021c",
}
Cyrillic = re.compile(r"[А-Яа-яЁё]")
Latin = re.compile(r"[A-Za-z]")
Chinese = re.compile(r"[A-Za-z0-9]+(?:[./'_–-][a-zA-Z0-9]+)*%?|[^\s]")
Other = re.compile(r"\S+")
EndMarks = ".?!,;:…。？，！；："


def Settings(Language):
    if Language not in Revisions:
        raise ValueError(Language)
    # German uses two beams and the previous translation. Italian and Chinese
    # require agreement across three consecutive translations.
    return {"language": Language, "method": "dual" if Language == "de" else "three",
            "minimum": 20640 if Language == "de" else 25760, "step": 5120, "beam": 3, "final_beam": 5}


def Pattern(Language):
    return Chinese if Language == "zh" else Other


def Units(Text, Language):
    return Pattern(Language).findall(Text)


@lru_cache(maxsize = 1)
def ChineseConverter():
    from opencc import OpenCC
    return OpenCC("t2s")


def RenderText(Text, Language):
    Text = " ".join(Text.split())
    Text = re.sub(r"\s+([,.!?;:»%)…])", r"\1", Text)
    Text = re.sub(r"([«(])\s+", r"\1", Text)
    if Language == "zh":
        Text = ChineseConverter().convert(Text)
        Text = re.sub(r"(?<!\d),|,(?!\d{3}(?:\D|$))", "，", Text)
        Text = re.sub(r"(?<!\d):|:(?!\d)", "：", Text)
        Text = Text.translate(str.maketrans("?!;", "？！；"))
        Text = re.sub(r"(?<=[一-鿿])\.(?=\s|$|[一-鿿])", "。", Text)
    return Text


def Display(Prefix, Best, Language, Short = False):
    if not Best.startswith(Prefix):
        return Prefix
    Start = len(Prefix)
    Stop = Start
    Limit = 8 if Language == "zh" else 3
    if Short:
        Limit = 2 if Language == "zh" else 1
    for I, Word in enumerate(Pattern(Language).finditer(Best, Start)):
        if I >= Limit or any(C.isdigit() for C in Word.group()):
            break
        Stop = Word.end()
    return Prefix + Best[Start:Stop].rstrip(EndMarks + " ")


def Shared(Options, Language, Hold):
    Streams = [Pattern(Language).finditer(Text) for Text in Options]
    Ends = []
    for Matches in zip(*Streams):
        if len({M.group() for M in Matches}) != 1:
            break
        Ends.append(Matches[0].end())
    Total = len(Units(Options[0], Language))
    Count = min(len(Ends), Total - Hold)
    if Count <= 0:
        return ""
    return Options[0][:Ends[Count - 1]].rstrip(EndMarks + " ")


class Policy:
    def __init__(self, Config):
        self.Config = Config
        self.Language = Config["language"]
        self.Source = ""
        self.Prefix = ""
        self.Last = ""
        self.Previous = ""
        self.Older = ""
        self.Next = 0
        self.Steps = []

    def Read(self, Moment, Source, Final):
        Source = " ".join(Source.split())
        # Ignore empty transcripts and spurious Cyrillic text at the start of an English recording.
        if (Cyrillic.search(Source) and not Latin.search(Source)) or not any(C.isalnum() for C in Source):
            Source = ""
        if Source:
            self.Last = Source
        if Final:
            self.Source = Source or self.Last
            return bool(self.Source)
        if Moment < self.Next:
            return False
        Source = Source.rstrip(".!?… ")
        if not Source or Source == self.Source:
            return False
        self.Next = Moment + self.Config["step"]
        self.Source = Source
        return True

    def Commit(self, Moment, Answers, Final):
        Best = Answers[0]
        if not Best.startswith(self.Prefix):
            raise ValueError("A committed prefix changed")
        if Final:
            self.Prefix = Best
            self.Steps.append(Best)
            return
        Best = self.Prefix + Best[len(self.Prefix):].rstrip(EndMarks + " ")
        if self.Previous and Moment >= self.Config["minimum"]:
            if self.Config["method"] == "dual":
                Options = [Best, *Answers[1:2], self.Previous]
            else:
                Options = [Best, self.Previous, self.Older]
            Fixed = Shared(Options, self.Language, 0)
            if Fixed.startswith(self.Prefix):
                self.Prefix = Fixed
        # A preview can use either the preceding translation or the second beam.
        Kept = [self.Prefix]
        for OtherText in [self.Previous, *Answers[1:2]]:
            if OtherText:
                Candidate = Shared([Best, OtherText], self.Language, 0)
                if Candidate.startswith(self.Prefix):
                    Kept.append(Candidate)
        Shown = max(Kept, key = len)
        if not Shown:
            Shown = Display(self.Prefix, Best, self.Language)
        if not self.Prefix and Moment < 12800 and len(self.Source.split()) < 2:
            Shown = ""
        self.Older, self.Previous = self.Previous, Best
        self.Steps.append(Display(self.Prefix, Shown, self.Language, Short = True))


class Translator:
    def __init__(self, Config, Folder, Device="cpu"):
        self.Config = Config
        self.Language = Config["language"]
        if Folder is None:
            from huggingface_hub import snapshot_download
            Folder = Path(snapshot_download("quickmt/quickmt-en-" + self.Language,
                                            revision=Revisions[self.Language],
                                            allow_patterns=["*.json", "model.bin", "*.spm.model"]))
        self.Source = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "src.spm.model"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file = str(Folder / "tgt.spm.model"))
        self.Vocabulary = set(json.loads((Folder / "target_vocabulary.json").read_text(encoding = "utf-8-sig")))
        if "<unk>" not in self.Vocabulary:
            raise ValueError("Target vocabulary is missing <unk>")
        self.Model = ctranslate2.Translator(str(Folder), device = Device,
                                           compute_type = "float16" if Device == "cuda" else "int8",
                                           intra_threads = 2, inter_threads = 1)

    def Decode(self, Pieces, Prefix, Forced):
        if Pieces[:len(Forced)] != Forced:
            raise ValueError("The forced target tokens changed")
        Text = RenderText(self.Target.decode(Pieces), self.Language)
        if Text.startswith(Prefix):
            return Text
        # SentencePiece may normalize punctuation in the prefix.
        Raw = self.Target.decode(Pieces)
        Head = self.Target.decode(Forced)
        if not Raw.startswith(Head):
            raise ValueError("Cannot recover the prefix boundary")
        Suffix = Raw[len(Head):]
        return Prefix + RenderText("A" + Suffix, self.Language)[1:]

    def Batch(self, Pairs, Final = False):
        if not Pairs:
            return []
        Sources = self.Source.encode([S for S, _ in Pairs], out_type = str, num_threads = 1)
        Prefixes = self.Target.encode([P for _, P in Pairs], out_type = str, num_threads = 1)
        # Simplified Chinese characters may be absent from the model vocabulary.
        Prefixes = [[P if P in self.Vocabulary else "<unk>" for P in Row] for Row in Prefixes]
        Beam = self.Config["final_beam" if Final else "beam"]
        Count = 1 if Final else 2
        Limit = min(448, max(max(len(S) * 3 + 12, len(P) + 32)
                             for S, P in zip(Sources, Prefixes, strict = True)))
        Answers = self.Model.translate_batch(
            Sources, target_prefix = Prefixes, beam_size = Beam, num_hypotheses = Count,
            max_input_length = 512, max_decoding_length = Limit, disable_unk = True,
            return_scores = False)
        return [[self.Decode(Tokens, Phrase, Forced) for Tokens in Answer.hypotheses]
                for (_, Phrase), Forced, Answer in zip(Pairs, Prefixes, Answers, strict = True)]


Cycle = re.compile(r"([㐀-鿿]{1,14}?)\1{4,}")
Speech = re.compile(r"\b(\w+(?:\s+\w+){0,3})(?:\s+\1){4,}\b", re.I)


def Loop(Source, Text, Fixed):
    for Match in Cycle.finditer(Text):
        if len(Match.group()) < 12 or Match.end() <= len(Fixed) or not set(Match.group(1)) - set("哈呵嘿"):
            continue
        if not Speech.search(re.sub(r"[^\w]+", " ", Source)):
            return Match
    return None


class Limited:
    def __init__(self, Model):
        self.Model = Model

    def translate_batch(self, *Args, **Options):
        return self.Model.translate_batch(*Args, **Options, no_repeat_ngram_size = 5)


class Checked:
    def __init__(self, Main):
        self.Main = Main
        self.Model = Main.Model
        self.Second = copy(Main)
        self.Second.Model = Limited(Main.Model)
        self.Retries = 0
        self.Fallbacks = 0

    def Batch(self, Pairs, Final = False):
        All = self.Main.Batch(Pairs, Final)
        Pending = []
        for I, ((Source, Fixed), Answers) in enumerate(zip(Pairs, All, strict = True)):
            if Loop(Source, Answers[0], Fixed):
                Pending.append(I)
            elif len(Answers) > 1:
                All[I] = [A for A in Answers if not Loop(Source, A, Fixed)]
        if not Pending:
            return All

        self.Retries += len(Pending)
        Revised = self.Second.Batch([Pairs[I] for I in Pending], Final)
        for I, Answers in zip(Pending, Revised, strict = True):
            Source, Fixed = Pairs[I]
            Good = [A for A in Answers if A.startswith(Fixed) and not Loop(Source, A, Fixed)]
            if not Good:
                Good = [A for A in All[I][1:] if A.startswith(Fixed) and not Loop(Source, A, Fixed)]
            if not Good:
                # Keep the fixed text and one copy of the repeated phrase.
                Best = All[I][0]
                Match = Loop(Source, Best, Fixed)
                Good = [Best[:max(len(Fixed), Match.end(1))]]
                self.Fallbacks += 1
            All[I] = Good
        return All


Titles = re.compile(r"(?:[a-z]|(?:[a-z]\.)+[a-z]|dr|mr|mrs|ms|prof|sr|jr|e\.g|i\.e|fig|no|vs)\.", re.I)


def Boundary(Words, Method):
    if Method == "whole":
        return None
    # Wait for one more word before treating a period as a sentence boundary.
    for I, Word in enumerate(Words[:-1], 1):
        Token = Word.rstrip('")»”’]')
        if Token.endswith(("?", "!", ".")) and not Titles.fullmatch(Token):
            return I
    return None


def Fold(Words):
    return [re.sub(r"[^\w]", "", Word.casefold()) for Word in Words]


def Cursor(Closed, Words):
    """Find the translated span after an insertion or deletion in the transcript."""
    N = len(Closed)
    if not N or Closed == Words[:N]:
        return N
    if len(Words) < N and Closed[:len(Words)] == Words:
        return len(Words)
    Candidate = Words[:N + 8]
    Prior = list(range(len(Candidate) + 1))
    for I, A in enumerate(Closed, 1):
        Row = [I]
        for J, B in enumerate(Candidate, 1):
            Row.append(min(Prior[J] + 1, Row[-1] + 1, Prior[J - 1] + int(A != B)))
        Prior = Row
    return min(range(len(Prior)), key = lambda J: (Prior[J], abs(J - N)))


class Session:
    def __init__(self, Config, Method):
        if Method not in ("whole", "sentence"):
            raise ValueError(Method)
        self.Config = Config
        self.Method = Method
        self.Input = Policy(Config)
        self.Current = Policy(Config)
        self.Offset = 0
        self.Separator = "" if Config["language"] == "zh" else " "
        self.Closed = []
        self.Done = ""
        self.Prefix = ""
        self.Text = ""
        self.Cuts = 0

    @property
    def Source(self):
        return self.Input.Source

    @property
    def Last(self):
        return self.Input.Last

    def Join(self, Text):
        if not self.Done or not Text:
            return self.Done or Text
        return self.Done + self.Separator + Text

    def Translate(self, Moment, Phrase, Final):
        Now = Moment - self.Offset
        if self.Current.Read(Now, Phrase, Final):
            Answers = yield self.Current.Source, self.Current.Prefix, Final
            self.Current.Commit(Now, Answers, Final)
        Fixed = self.Join(self.Current.Prefix)
        Proposed = self.Join(self.Current.Steps[-1]) if self.Current.Steps else self.Done
        if not Fixed.startswith(self.Prefix) or not Proposed.startswith(Fixed):
            raise ValueError("Committed text changed across a sentence boundary")
        self.Prefix = Fixed
        self.Text = Proposed

    def Step(self, Moment, English, Final):
        if not self.Input.Read(Moment, English, Final):
            if Final:
                self.Text = self.Prefix
            return
        Words = self.Source.split()
        Normalized = Fold(Words)
        Start = Cursor(self.Closed, Normalized)
        while True:
            Length = Boundary(Words[Start:], self.Method)
            if Length is None:
                break
            End = Start + Length
            yield from self.Translate(Moment, " ".join(Words[Start:End]), True)
            self.Closed = Normalized[:End]
            self.Done = self.Prefix
            self.Cuts += 1
            self.Current = Policy(self.Config)
            self.Offset = max(0, Moment - 7840)
            Start = End
        if Start < len(Words) or Final:
            yield from self.Translate(Moment, " ".join(Words[Start:]), Final)


def Send(Model, Work):
    """Batch concurrent requests with the same source and committed translation."""
    Tasks = [(Step, None) for Step in Work]
    while Tasks:
        Requests = {False: defaultdict(list), True: defaultdict(list)}
        for Step, Answer in Tasks:
            try:
                Text, Prefix, Final = Step.send(Answer)
            except StopIteration:
                continue
            Requests[Final][Text, Prefix].append(Step)
        Tasks = []
        for Final, Group in Requests.items():
            if not Group:
                continue
            Results = Model.Batch(list(Group), Final)
            for Pair, Answer in zip(Group, Results, strict = True):
                Tasks.extend((Step, Answer) for Step in Group[Pair])


class Multilingual:
    def __init__(self, Language, Folder=None, Device="cpu", Baseline=False):
        self.Config = Settings(Language)
        self.Model = Translator(self.Config, Folder, Device)
        self.Method = "whole" if Baseline or Language == "zh" else "sentence"
        if Language == "zh" and not Baseline:
            self.Model = Checked(self.Model)

    def Translate(self, Transcript, End):
        State = Session(self.Config, self.Method)
        for Moment, Text in Transcript:
            Send(self.Model, [State.Step(Moment, Text, Moment == End)])
            yield Moment, State.Prefix, State.Text
