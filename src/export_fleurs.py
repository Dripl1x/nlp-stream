import gzip
import json

from audit_speech import Factory, Verify
from corpus import Read, Results
from quality import Events, Times, Tokens
from replay import Inputs, Reports

Rate = 16000
File = Results / "fleurs.jsonl.gz"


def Collect():
    Plan = Read(Reports / "decision.json")
    Labels, Audio, English = Inputs("test")
    Output = {}
    for Id, Label in Labels.items():
        Record = Audio[Id]
        Output[Id] = {"id": Id, **Label, "heard": Record["trace"][-1][1], "samples": Record["length"],
                      "reference_tokens": len(Tokens(Label["target"])), "versions": {}}
    Recordings = {"": Audio}
    for Name, Choice in Plan["versions"]["test"].items():
        Kind = Choice["input"]
        if Kind not in Recordings:
            Other, Waves, Sources = Inputs("test", Kind)
            if Labels != Other or Sources != English:
                raise ValueError("Разные ответы или итоговые расшифровки")
            Recordings[Kind] = Waves
        Data = Verify(Plan, "test", Choice, Labels, Recordings[Kind], English)
        for Id in Labels:
            Record = Data[Id]
            if Choice["mode"] == "offline":
                Value = {"text": Record}
            else:
                Text, Written, Duration, Joins = Times(Record)
                if round(Rate * Duration) != Output[Id]["samples"]:
                    raise ValueError("Не совпадает длительность")
                History = Events(Record, Factory(Choice["draft"])())
                Value = {"text": Text, "commits": Record["events"],
                         "token_times": [round(Rate * T) for T in Written],
                         "screen": [[round(Rate * T), Line] for T, Line in History]}
            Output[Id]["versions"][Name] = Value
        print(Name, len(Data), flush = True)
    return Output


def Export():
    Rows = Collect()
    Data = "".join(json.dumps(Row, ensure_ascii = False, separators = (",", ":")) + "\n"
                   for Row in Rows.values()).encode("utf-8")
    if File.exists():
        if gzip.decompress(File.read_bytes()) != Data:
            raise ValueError("В папке уже есть другой журнал")
        return
    Temporary = File.with_suffix(".partial")
    Temporary.write_bytes(gzip.compress(Data, compresslevel = 6, mtime = 0))
    if gzip.decompress(Temporary.read_bytes()) != Data:
        raise ValueError("Не удалось восстановить записи")
    Temporary.replace(File)


if __name__ == "__main__":
    Export()
