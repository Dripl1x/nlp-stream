from fluent import Fluent
from instant import Words
from instant_live import LivePreview


class SteadyLive(LivePreview):
    def Reset(self):
        super().Reset()
        self.View = Fluent()

    def Read(self, Packet, Final):
        Answer = super().Read(Packet, Final)
        # При короткой паузе LivePreview может уточнить текст между шагами.
        if self.View.Start is not None:
            self.View.Start.Text = self.View.Text
            self.View.Start.Since = self.View.Since
            if len(Words(self.View.Text)) >= 3:
                self.View.Start = None
        return Answer
