import threading
from unittest.mock import patch

import numpy as np

import window
from corpus import Corpus, Input, Read
from simul_live import Buffer, FileStream, Simultaneous
from stream import Audio, Rate, Root


def Split(Wave):
    for Start in range(0, len(Wave), 640):
        yield Wave[Start:Start + 640]


def Inspect(Session, Packets, Stop):
    Lines = []
    Previous = ""
    for Source, Caption, Seconds, Final in Session.Lines(Packets, Stop):
        Prefix = Session.Confirmed
        if not Prefix.startswith(Previous) or not Caption.startswith(Prefix):
            raise ValueError(f"Изменилась зафиксированная часть в {Seconds}")
        Previous = Prefix
        Tail = Caption[len(Prefix):]
        if len(Tail.split()) > 3 or any(Letter.isdigit() for Letter in Tail) or Final and Tail:
            raise ValueError(f"Недопустимый черновик в {Seconds}")
        Lines.append((Source, Caption, Seconds, Final))
        if Final:
            Previous = ""
    return Lines


def Messages(Session, Kind, Packets, Wave):
    Worker = window.Worker()
    with patch("window.Play"), patch("simul_live.FileStream", return_value = iter(Packets)), \
         patch("sound.SystemFrames", return_value = Split(Wave)), \
         patch("simul_live.Simultaneous", return_value = Session):
        Worker.Run(Kind, "speech")
    Items = list(Worker.Messages.queue)
    for Event in Items:
        if Event[0] == "error":
            raise ValueError(Event[1])
    Lines = [M for M in Items if M[0] == "line"]
    if not Lines or Items[-1] != ("done",):
        raise ValueError("Нет результата в очереди интерфейса")
    Finished = [Text for Event, Source, Text, Time, End in Lines if End]
    return Lines, Finished


def Check():
    Session = Simultaneous()
    Stop = threading.Event()
    Wave = Audio(Root / "data" / "fleurs" / "dev" / window.Demo, Stop)
    Packets = list(Buffer(Session.Burst).Add(Wave, True))
    Cut = len(Wave) * 2 // 3
    Other = np.concatenate((Wave[:Cut], Wave[:Cut][::-1]))
    Normal = Inspect(Session, Packets, Stop)
    Changed = Inspect(Session, Buffer(Session.Burst).Add(Other, True), Stop)
    Same = [Row for Row in Normal if round(Row[2] * Rate) < Cut]
    if not Same or Same != Changed[:len(Same)] or not Same[-1][1] or Normal[-1][0] == Changed[-1][0]:
        raise ValueError("Перевод начала зависит от будущего звука")
    if Inspect(Session, Packets + Packets, Stop) != Normal + Normal:
        raise ValueError("Остался контекст предыдущей записи")
    Stop.set()
    if list(FileStream(Wave, Stop, Session.Burst)) or Inspect(Session, Packets, Stop):
        raise ValueError("Не сработала остановка")
    Stop.clear()
    Lines, Full = Messages(Session, "demo", Packets, Wave)
    if Full != [Normal[-1][1]] or not any(Item[2].endswith("…") for Item in Lines if not Item[-1]):
        raise ValueError("Не совпадает результат примера в окне")
    Phrases = []
    Ids = list(Corpus("dev"))
    for Id in [Ids[0], Ids[len(Ids) // 12]]:
        X = Audio(Root / "data" / "fleurs" / "dev" / (Id + ".wav"), Stop)
        Meta = Read(Input("dev") / f"{Id}.json")
        X = X[Meta["start"]:Meta["start"] + Meta["length"]]
        Phrases.extend([X, np.zeros(6400, dtype = np.float32)])
    Example = np.concatenate(Phrases)
    Continuous = Inspect(Session, Session.Stream(Split(Example)), Stop)
    Final = [Row[1] for Row in Continuous if Row[-1] and Row[1]]
    Received, Shown = Messages(Session, "system", [], Example)
    if len(Final) != 2 or Final != Shown:
        raise ValueError("Ошибка передачи двух записей в окно")
    if Inspect(Session, Session.Stream(Split(np.zeros(Rate * 2, dtype = np.float32))), Stop):
        raise ValueError("Показан текст на тишине")
    print("Одинаковых начальных блоков", len(Same))
    print("Сброс, остановка, тишина, пример и поток из двух фраз проверены")
    print(Normal[-1][1])


if __name__ == "__main__":
    Check()
