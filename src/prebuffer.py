from collections import deque


def Keep(Levels, Limit):
    N = len(Levels)
    Offset = max(0, N - 7)
    if Limit > 7:
        Bound = max(0, N - Limit)
        Offset = Bound
        for End in range(N, Bound + 2, -1):
            Recent = Levels[End - 3:End]
            if max(Recent) < 0.00028 or max(Recent) <= 1.15 * min(Recent) + 0.000005:
                Offset = min(End - 2, max(0, N - 7))
                break
    while N - Offset > 2 and Levels[Offset] < 0.000002:
        Offset += 1
    return N - Offset


class History:
    def __init__(self, Limit):
        self.Limit = Limit
        self.Window = deque(maxlen = Limit)

    def Wait(self, Level, Frame):
        self.Window.append((Level, Frame))

    def Begin(self, Frame):
        if not self.Window:
            return Frame
        import numpy as np
        Count = Keep([Level for Level, Part in self.Window], self.Limit)
        Earlier = [Part for Level, Part in self.Window][-Count:]
        self.Window.clear()
        return np.concatenate(Earlier + [Frame])
