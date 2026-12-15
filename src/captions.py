import json
import re
from pathlib import Path

from publish import Caption, ModelWeights
from stability import Quick, Predictor

Settings = Path(__file__).parent / "modes.json"


def Format(Prefix):
    Text = re.sub(r"\s+([,.!?;:»%)…])", r"\1", Prefix)
    return re.sub(r"([«(])\s+", r"\1", Text)


class Live:
    def __init__(self, Name = None):
        if Name == None:
            Options = json.loads(Settings.read_text(encoding = "utf-8"))
            Name = Options.get("model", "quick")
        self.Gate = Predictor(ModelWeights(Name))
        if Name == "opus":
            Name = "large"
        self.Translator = Quick(Threads = 3, Name = Name)
        self.Translator.Batch([("This is an example.", "")])

    def Start(self, Mode):
        self.State = Caption(Mode, self.Gate)

    def Step(self, Text, Samples, Final):
        if self.State.Read(Samples, Text, Final):
            Pairs = [(self.State.Source, self.State.Prefix)]
            Answer = self.Translator.Batch(Pairs, Final)[0]
            self.State.Commit(Samples, Answer, Final)
        return Format(self.State.Prefix)


def Simultaneous(Recognizer, Translator, Blocks, Stop, Mode):
    Options = json.loads(Settings.read_text(encoding = "utf-8"))
    Samples = 0
    Recognizer.Reset()
    Translator.Start(Options[Mode])
    for Block, Final in Blocks:
        if Stop.is_set():
            return
        Samples += len(Block)
        Source = Recognizer.Read(Block, Final)
        CaptionText = Translator.Step(Source, Samples, Final)
        yield Source, CaptionText, Samples / 16000, Final
        if Final:
            Samples = 0
            Recognizer.Reset()
            Translator.Start(Options[Mode])
