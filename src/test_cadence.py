from random import Random

import numpy as np

from cadence import Blocks, Positions
from corpus import Read, Results
from leading import Amount, Padding, Replace, SignalFor
from stream import torch
from relisten import Positions as Original
from simul_live import Buffer, Route, SpeechDetector
from stream import Packets
from turn_data import Signals


def CheckBuffers():
    Generator = Random(42)
    Lengths = [1, 150, 5279, 5280, 5281, 7839, 7840, 7841, 10400, 15520, 38560, 41120, 41121, 237653]
    Lengths.extend(Generator.randint(100, 411000) for I in range(300))
    for Size in Lengths:
        Wave = np.arange(Size, dtype = np.float32)
        Alternative = list(Blocks(Packets(Wave, 160)))
        Sample = [int(X[-1] + 1) for X, End in Alternative if X[-1] + 1 >= 7840 or End]
        if Sample != Positions(Size) or not set(Original(Size)).issubset(Sample):
            raise ValueError(Size)
        for Burst in [True, False]:
            Slicer = Buffer(Burst)
            Sent = []
            for First in range(0, Size, 640):
                Sent.extend(Slicer.Add(Wave[First:First + 640], First + 640 >= Size))
            Ends = np.cumsum([len(Block) for Block, Final in Sent]).tolist()
            Wanted = Original(Size)
            if Burst:
                Wanted = Positions(Size)
            if Ends != Wanted or not np.array_equal(Wave, np.concatenate([X for X, End in Sent])):
                raise ValueError(f"Другая последовательность блоков, длина {Size}")
            if sum(End for X, End in Sent) != 1 or not Sent[-1][1]:
                raise ValueError("Нарушена граница записи")
    print("Сегментация и восстановление", len(Lengths), flush = True)


def CheckOpening():
    Wave = torch.linspace(-1, 1, 24000)
    Other = -Wave
    for Name in [*Padding, "burst", ""]:
        for Position in (511, 7840, 10400, 12960, 15520):
            for Final in (True, False):
                Valid = Wave[:Position]
                A = SignalFor(Valid, Name, Final)
                Other[:Position] = Wave[:Position]
                B = SignalFor(Other[:Position], Name, Final)
                if not torch.equal(A, B) or not torch.equal(A[:Position], Valid):
                    raise ValueError("Добавление тишины изменило доступную речь")
                if len(A) != Position + Amount(Name, Position, Final) or A[Position:].count_nonzero():
                    raise ValueError("Лишний звук в начале")
                if Final and len(A) != Position:
                    raise ValueError("Изменился конец короткой записи")
    Source = {"length": 10400, "trace": [[7840, "A"], [10400, "B"]]}
    if Replace(Source, "pad", {7840: "C"})["trace"] != [[7840, "C"], [10400, "B"]]:
        raise ValueError("Изменился конечный текст короткой фразы")
    print("Тишина, частичные блоки и конец короткой записи проверены", flush = True)


def CheckConfirmation():
    from history import Fields
    from speech_policy import Minimum, State, Weights
    Generator = np.random.default_rng(42)
    Words = ["У", "него", "уже", "есть", "билет"]
    Cases = 0
    for Input in ["", "burst"]:
        for Features in ["", "limited"]:
            for Name, Time in Minimum.items():
                Mode = Input + Features + Name + "-strip-55"
                Gate = Weights(Mode)
                Slower = State(Mode, Gate)
                Earlier = State(Mode.replace(Name, "confirm"), Gate)
                for I in range(24):
                    Rows = Generator.uniform(size = (len(Words), len(Fields))).tolist()
                    Before, Draft = Slower.Select(Words, Rows, Time - 1)
                    Expected, Scores = Earlier.Select(Words, Rows, Time)
                    Actual = Slower.Select(Words, Rows, Time)
                    if Before or Draft != Scores or Actual != (Expected, Scores):
                        raise ValueError(f"Изменилась подсказка при отсрочке подтверждения, {Mode}")
                    Cases += 1
    print("Проверено моментов подтверждения", Cases, flush = True)


def CheckTimes():
    Data = Read(Results / "energy-dev" / "group-0000.json")
    Plan = Read(Results / "context8-choice.json")
    ListenerModel = SpeechDetector()
    for Name, Wave, Marks in Signals("dev", Data["ids"]):
        if Name == "native":
            continue
        Until = 0
        Endpoints = []
        def Frames():
            nonlocal Until
            for I in range(0, len(Wave), 640):
                Until = min(I + 640, len(Wave))
                yield Wave[I:Until]
        Previous = 0
        Total = 0
        for Packet, End in Route(Frames(), ListenerModel, Plan["limits"], True):
            Total += len(Packet)
            if Previous == 0 and not End and Total != 7840:
                raise ValueError("Поздний первый пакет")
            Previous = Total
            if End:
                Endpoints.append(Until)
                Total = 0
                Previous = 0
        if len(Endpoints) != len(Marks):
            raise ValueError(f"Ожидалось {len(Marks)} границ, обнаружено {len(Endpoints)}")
        for (Begin, Finish), Time in zip(Marks, Endpoints):
            if not Finish <= Time <= Finish + int(Name) * 16:
                raise ValueError(f"Неверная граница {Name}")
        print(Name, len(Endpoints), "верных границ", flush = True)


if __name__ == "__main__":
    CheckBuffers()
    CheckOpening()
    CheckConfirmation()
    CheckTimes()
