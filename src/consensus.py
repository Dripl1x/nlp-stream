from collections import Counter


from publish import Prepare
from retranslate import Repeated
from stability import Describe, Quick, Root


def Phrases(Words):
    Tokens = [Word.lower() for Word in Words]
    Counts = Counter()
    for Size in [1, 2, 3]:
        for Start in range(len(Tokens) - Size + 1):
            Counts[tuple(Tokens[Start:Start + Size])] += 1
    return Counts


def Agreement(Options):
    Counts = [Phrases(Words) for Words in Options]
    Sizes = [sum(Items.values()) for Items in Counts]
    Values = [1.0] * len(Options)
    for First in range(len(Options)):
        for Second in range(First):
            Both = Sizes[First] + Sizes[Second]
            Common = sum((Counts[First] & Counts[Second]).values())
            Score = 2 * Common / max(1, Both)
            Values[First] += Score
            Values[Second] += Score
    return [Value / len(Options) for Value in Values]


class Candidates:
    def __init__(self, Text, Source, Prefix, Part, Decoder, Final):
        self.Text = Text
        self.Source = Source
        self.Part = Part
        self.Start = len(Prefix)
        self.Final = Final
        self.Tails = []
        self.Options = []
        self.Lengths = []
        self.Shared = None
        self.Cache = {}
        for Tokens in Part.hypotheses:
            if Tokens[:self.Start] != Prefix:
                raise ValueError("Изменилось фиксированное начало")
            Tail = Tokens[self.Start:]
            Words = Decoder.decode(Tail).split()
            self.Tails.append(Tail)
            self.Options.append(Words)
            self.Lengths.append(len({Word.lower() for Word in Words if any(C.isalnum() for C in Word)}))

    def Pick(self, Method):
        if Method in self.Cache:
            return self.Cache[Method]
        Word = 0
        Weight = 0
        if Method == "long":
            Word = 0.02
        if Method == "common":
            Weight = 0.6
        if Method == "both":
            Word = 0.02
            Weight = 0.6
        if Method == "light":
            Word = 0.01
            Weight = 0.3
        if Weight and self.Shared == None:
            self.Shared = Agreement(self.Options)
        Values = []
        for Index, Score in enumerate(self.Part.scores):
            Value = Score + Word * self.Lengths[Index]
            if Weight:
                Value += Weight * self.Shared[Index]
            Values.append(Value)
        Order = sorted(range(len(Values)), key = Values.__getitem__, reverse = True)
        Best = Order[0]
        Options = [self.Options[Rank] for Rank in Order[:3]]
        Features = []
        if not self.Final and Options[0]:
            Scores = [self.Part.scores[Rank] for Rank in Order[:3]]
            Attention = self.Part.attention[Best][self.Start:]
            Features = Describe(self.Text, self.Source, self.Tails[Best], Options, Scores, Attention)
        self.Cache[Method] = (Options, Features)
        return self.Cache[Method]


class Decoder(Quick):
    def __init__(self, Beam = 4):
        super().__init__(Device = "cuda", Name = "precise")
        self.Tag = [">>rus<<"]
        self.Beam = Beam

    def Batch(self, Pairs, Final = False):
        Sources = []
        Prefixes = []
        for Text, Published in Pairs:
            Sources.append(self.Tag + self.Source.encode(Text, out_type = str) + ["</s>"])
            Prefixes.append(self.Target.encode(Published, out_type = str))
        Limit = max(2 * max(map(len, Sources)) + 12, max(map(len, Prefixes)) + 12)
        Output = self.Model.translate_batch(Sources, target_prefix = Prefixes, beam_size = self.Beam,
                                            num_hypotheses = self.Beam, disable_unk = True,
                                            max_decoding_length = Limit, no_repeat_ngram_size = 5,
                                            return_scores = True, return_attention = not Final)
        return [Candidates(Pair[0], Source, Prefix, Part, self.Target, Final)
                for Pair, Source, Prefix, Part in zip(Pairs, Sources, Prefixes, Output)]


class Policy(Repeated):
    def __init__(self, Setting, Model):
        self.Method, Style, Risk = Setting.split("-")
        self.Recheck = Style == "pause"
        if self.Recheck:
            Style = "strip"
        Base = f"{Style}-vote-3-1-{Risk}"
        if Style == "end":
            Base = "strip-end-0-0-0"
        if Style == "match":
            Base = "strip-match-3-1-0"
        super().__init__(Base, Model)

    def Read(self, Moment, Source, Final):
        if self.Recheck and not Final and self.Previous:
            Current = Prepare(Source.rstrip(".!?… "), False, "vote")
            if Current and Current == self.Source and Moment >= self.Next:
                self.Next = Moment + self.Step
                return True
        return super().Read(Moment, Source, Final)

    def Commit(self, Moment, Answer, Final):
        super().Commit(Moment, Answer.Pick(self.Method), Final)
