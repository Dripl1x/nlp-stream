import numpy as np

from captions import Format
from instant import Instant
from preview import BeforeNumber, Preview
from revision_live import Subtitles


class LivePreview(Subtitles):
    def __init__(self):
        super().__init__(8, "consensus")

    def Reset(self):
        super().Reset()
        self.State = Instant(self.Mode, self.Model)
        self.View = Preview()
        self.LastStep = 0
        self.Peak = 0
        self.Pause = False
        self.Confirmed = ""

    def Read(self, Packet, Final):
        Text, Fixed, Seconds, Final = super().Read(Packet, Final)
        self.Confirmed = Fixed
        if Final:
            return Text, Fixed, Seconds, True
        if self.LastStep < len(self.State.Steps):
            self.View.Show(self.State.Steps[-1], False)
            self.LastStep = len(self.State.Steps)
        # В короткой паузе даём конец фразы предварительно. Границу
        # по-прежнему определяет Segments, состояние переводчика не меняем.
        if len(Packet) >= 2560:
            Energy = float(np.sqrt(np.mean(Packet ** 2)))
            self.Peak = max(self.Peak * 0.9, Energy)
            Tail = float(np.sqrt(np.mean(Packet[-2560:] ** 2)))
            Quiet = Tail < max(0.00006, min(0.0007, self.Peak * 0.04))
            if Quiet and not self.Pause and Text and self.Size >= 15520:
                Pair = (Text, self.State.Prefix)
                Answer = self.Translation.Batch([Pair], True)[0]
                Words = BeforeNumber(Answer.Pick("both")[0][0][:3])
                Full = Format((self.State.Prefix + " " + " ".join(Words)).strip())
                if Full.startswith(Fixed) and len(Full) >= len(self.View.Text):
                    self.View.Text = Full
                    self.View.Since = self.Size
            self.Pause = Quiet
        return Text, self.View.Text, Seconds, False
