from instant import Words
from preview import Preview
from steady import Steady


class Fluent(Steady):
    def __init__(self, Threshold = 0.9):
        super().__init__(Threshold)
        self.Start = Preview()

    def Show(self, Step, Final):
        if self.Start is None:
            return super().Show(Step, Final)
        self.Text = self.Start.Show(Step, Final)
        self.Since = self.Start.Since
        self.Previous = Words(Step[2])
        if len(Words(self.Text)) >= 3 or Final:
            self.Start = None
        return self.Text
