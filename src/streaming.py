"""English to Russian decoding from successive GigaAM transcripts (v6)."""

import argparse
import re
from collections import Counter
from pathlib import Path

import ctranslate2
import sentencepiece

from evaluate import Rate, Read, Words
from stability import Common, Describe, Fields, Marks, Memory, Risk, Root

Repeated = Fields.index("Repeated")


def Format(Prefix):
    Text = re.sub(r"\s+([,.!?;:»%)…])", r"\1", Prefix)
    return re.sub(r"([«(])\s+", r"\1", Text)


def BeforeNumber(Tail):
    for Index, Word in enumerate(Tail):
        if any(Char.isdigit() for Char in Word):
            return Tail[:Index]
    return Tail


class Draft:
    def __init__(self, First, Third, Late, Change = 0.62, Hold = 0.64):
        self.First = First
        self.Third = Third
        self.Late = Late
        self.Change = Change
        self.Hold = round(Hold * 16000)
        self.Text = ""
        self.Since = 0
        self.Previous = []
        self.Reached = False

    def Show(self, Step, Final):
        Time, Fixed, Full, Scores = Step
        if Final:
            self.Text = Fixed
            return Fixed
        Suffix = Full[len(Fixed):]
        Parts = Suffix.split()
        Scores = Scores[-len(Parts):]
        Parts = BeforeNumber(Parts)[:3]
        Size = len(Words(Fixed))
        Tokens = Words(Full)
        Same = Common(Tokens, self.Previous)
        self.Previous = Tokens
        Old = Words(self.Text)
        End = 0
        for I, (Part, Score) in enumerate(zip(Parts, Scores)):
            Position = Size + I
            Limit = self.Late
            if Position == 0:
                Limit = self.First
                if Time > 10400:
                    Limit = min(Limit, self.Third)
            elif Position < 3:
                Limit = self.Third
                if Time <= 10400:
                    Limit = max(Limit, 0.68)
            elif Position < 5:
                Limit = min(self.Late, max(0.76, self.Late - 0.08))
            if Position < Same:
                Limit -= 0.09
            if Score < Limit:
                break
            End += 1
        Extra = " ".join(Parts[:End]).rstrip(Marks)
        Current = Fixed
        if Extra:
            if Suffix.startswith(" "):
                Current += " "
            Current += Extra
        if self.Text.startswith(Fixed) and not Current.startswith(self.Text):
            New = Words(Current)
            Shared = Common(Old, New)
            if Shared < len(Old):
                Pos = max(0, Shared - Size)
                Strong = Pos < len(Scores) and Scores[Pos] >= self.Change
                Grows = len(New) > len(Old)
                Repeated = Same > Shared
                Expired = Time - self.Since >= self.Hold
                if self.Reached and not Repeated and not Strong:
                    return self.Text
                if not Grows and not Repeated and not Expired:
                    return self.Text
                if Grows and not (Repeated or Strong or Expired or len(New) >= 3):
                    return self.Text
                if len(New) < len(Old) and not Repeated:
                    return self.Text
        if Current != self.Text:
            self.Text = Current
            self.Since = Time
            if len(Words(Current)) >= 3:
                self.Reached = True
        return self.Text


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
        for Tokens in Part.hypotheses:
            if Tokens[:self.Start] != Prefix:
                raise ValueError("The decoder changed the committed prefix")
            Tail = Tokens[self.Start:]
            Words = Decoder.decode(Tail).split()
            self.Tails.append(Tail)
            self.Options.append(Words)
            self.Lengths.append(len({Word.lower() for Word in Words if any(C.isalnum() for C in Word)}))

    def Pick(self):
        Shared = Agreement(self.Options)
        Values = [Score + .02 * self.Lengths[I] + .6 * Shared[I]
                  for I, Score in enumerate(self.Part.scores)]
        Order = sorted(range(len(Values)), key = Values.__getitem__, reverse = True)
        Best = Order[0]
        Options = [self.Options[Rank] for Rank in Order[:3]]
        Features = []
        if not self.Final and Options[0]:
            Scores = [self.Part.scores[Rank] for Rank in Order[:3]]
            Attention = self.Part.attention[Best][self.Start:]
            Features = Describe(self.Text, self.Source, self.Tails[Best], Options, Scores, Attention)
        return Options, Features


class Decoder:
    def __init__(self, Folder, Device="cpu"):
        self.Tag = [">>rus<<"]
        self.Source = sentencepiece.SentencePieceProcessor(model_file=str(Folder / "source.spm"))
        self.Target = sentencepiece.SentencePieceProcessor(model_file=str(Folder / "target.spm"))
        self.Model = ctranslate2.Translator(str(Folder), device=Device, intra_threads=2, inter_threads=1,
                                           compute_type="float16" if Device == "cuda" else "int8")
        self.Beam = 8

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


Numbers = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def Spell(Match):
    return Numbers[int(Match.group())]


def Tokenizer(File=None):
    if File is None:
        from huggingface_hub import hf_hub_download
        File = hf_hub_download("quickmt/quickmt-en-ru", "src.spm.model",
                               revision="c1d88c45631270d507ec1a5bf6da1a0813f85cc1")
    return sentencepiece.SentencePieceProcessor(model_file=str(File))


def Fragment(Word, Encoder):
    if not Word[-1].isalpha():
        return False
    if len(Word) == 1:
        return Word not in ("a", "A", "I")
    Pieces = Encoder.encode(Word, out_type=str)
    return len(Pieces) > 1 and len(Pieces[-1]) <= 3


def Prepare(Text, Final, Encoder):
    if not Final:
        Parts = Text.rstrip(".!?… ").rsplit(maxsplit=1)
        if len(Parts) == 2 and Fragment(Parts[1], Encoder):
            Text = Parts[0]
        else:
            Text = Text.rstrip(".!?… ")
    return re.sub(r"(?<=\s)(?:[1-9]|10)(?=\s+[a-z])", Spell, Text)


class Reader:
    def __init__(self, Encoder, Gate):
        self.Encoder = Encoder
        self.Gate = Gate
        self.Memory = Memory()
        self.Draft = Draft(.65, .3, 1.1, .62, .64)
        self.Next = 12960
        self.Source = ""
        self.Prefix = ""
        self.Raw = ""
        self.Last = ""
        self.Extra = ""
        self.Provisional = False
        self.Events = []

    def Read(self, Moment, Source, Final):
        if not Final and Moment <= 10400 and not self.Prefix:
            if " ".join(Words(Source)) in ("yeah", "okay", "ok", "uh", "mm", "mm hmm", "um", "hmm"):
                return None
        self.Raw = Source
        if Source:
            self.Last = Source
        elif Final:
            Source = self.Last
        if not Source:
            return None
        Text = Prepare(Source, Final, self.Encoder)
        if Final or (Moment >= self.Next and Text != self.Source and len(Text.split()) >= 2):
            self.Source = Text
            self.Next = Moment + 2560
            self.Provisional = False
            return Text

        # Until the first scheduled update the decoder may only offer a preview.
        Extra = Source.rstrip(".!?… ")
        if self.Source or self.Extra == Extra or Extra.casefold() in ("the", "a", "an") or not Words(Extra):
            return None
        self.Provisional = True
        self.Extra = Extra
        return Extra

    def Select(self, Rows, Moment):
        if not Rows:
            return 0, []
        Prefix, Word, Reference = self.Gate.Predict(Rows).T
        Confidence = [round(float(P), 4) for P in .63 * Prefix + .37 * Word]
        if Moment < 25760:
            return 0, Confidence
        Scores = .40 * Prefix + .50 * Word + .10 * Reference
        # Maximize the cumulative gain over consecutive repeated words.
        Keep = 0
        Gain = Best = 0.
        for I, Row in enumerate(Rows):
            if not Row[Repeated]:
                break
            Gain += float(Scores[I]) - .65
            if Gain > Best:
                Best = Gain
                Keep = I + 1
        return Keep, Confidence

    def Commit(self, Moment, Answer, Final):
        Prefix = self.Prefix
        if Final:
            Options, _ = Answer.Pick()
            Words = Options[0]
            Segment = " ".join(Words)
            Confidence = []
        else:
            Words, Rows = self.Memory.Features(Answer, self.Raw, Prefix, Moment)
            Count, Confidence = self.Select(Rows, Moment)
            if self.Provisional:
                Count = 0
            Segment = " ".join(Words[:Count]).rstrip(Marks)
        if Segment:
            self.Events.append([Moment, Segment])
            self.Prefix = (Prefix + " " + Segment).strip()
            self.Memory.Last = Moment
        Fixed = Format(self.Prefix)
        Text = Fixed
        if not Final:
            Text = Format((Prefix + " " + " ".join(Words)).strip()).rstrip(".!?… ")
            if not Text.startswith(Fixed):
                Text = Fixed
        Shown = self.Draft.Show((Moment, Fixed, Text, Confidence), Final)
        return Fixed, Shown


class Russian:
    def __init__(self, Directory, Device="cpu", TokenizerFile=None):
        self.Full = Decoder(Directory / "full", Device)
        self.Mixed = Decoder(Directory / "mixed", Device)
        self.Encoder = Tokenizer(TokenizerFile)
        self.Gate = Risk(Root / "models" / "stability.npz")

    def Translate(self, Transcript, End):
        State = Reader(self.Encoder, self.Gate)
        for Moment, English in Transcript:
            Final = Moment == End
            Text = State.Read(Moment, English, Final)
            if Text is None:
                continue
            Model = self.Mixed if not Final and len(Text.split()) <= 6 else self.Full
            Answer = Model.Batch([(Text, State.Prefix)], Final)[0]
            Fixed, Shown = State.Commit(Moment, Answer, Final)
            yield Moment, Fixed, Shown


if __name__ == "__main__":
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--language", choices=["ru", "de", "it", "zh"], default="ru")
    Parser.add_argument("--example", default="851494165324091609", help="FLEURS recording ID")
    Parser.add_argument("--models", type=Path, help="directory with the local translation model(s)")
    Parser.add_argument("--tokenizer", type=Path, help="English SentencePiece file for fragment detection (ru)")
    Parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    Args = Parser.parse_args()
    Row = next((R for R in Read("fleurs") if R["id"] == Args.example), None)
    if Row is None:
        Parser.error("Unknown recording ID")
    if Args.language == "ru":
        Folder = Args.models or Root / "models" / "cache"
        if not all((Folder / Mode / "model.bin").is_file() for Mode in ("mixed", "full")):
            Parser.error("Run python src/adapt.py to prepare the two Russian models")
        Model = Russian(Folder, Args.device, Args.tokenizer)
    else:
        from multilingual import Multilingual
        Model = Multilingual(Args.language, Args.models, Args.device)
    print(Row["source"])
    print("Seconds  Committed text [preview]")
    Previous = ("", "")
    for Moment, Fixed, Shown in Model.Translate(Row["transcript"], Row["samples"]):
        if (Fixed, Shown) != Previous:
            Preview = Shown[len(Fixed):].strip()
            Suffix = f" [{Preview}]" if Preview else ""
            print(f"{Moment / Rate:7.2f}  {Fixed}{Suffix}")
            Previous = Fixed, Shown
