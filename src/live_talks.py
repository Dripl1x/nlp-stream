"""Перевод целых докладов с общим для v5 и v6 словарём подтверждённых слов."""

import argparse
import gc
import threading

from acl_data import Folder, Ids, VerifyAudio
from corpus import Check, Digest, FilesHash, Read, Save
from live_prefix import Count, Prepare
from replay import Provenance, Reports, WriteTable
from talks import Output, Plan, Report, Timing, TranslateFile


def Protocol():
    Files = FilesHash(["live_talks.py", "live_prefix.py", "talks.py"])
    Files["decision"] = Digest(Reports / "decision.json")
    for Version in ["v5", "v6"]:
        for Name in Ids:
            Path = Output / f"{Version}-{Name}.json"
            if Path.exists() and Read(Path).get("vocabulary") != Files:
                raise ValueError(f"Другой способ обработки неизвестных токенов в {Path.name}")
    return Files


def Run():
    from simul_live import LiveConfig, Simultaneous
    from steady_live import SteadyLive
    from stream import Audio, torch
    from chain_scores import Scripts as ChainCode
    VerifyAudio()
    Info = Read(Reports / "decision.json")
    Check(Output, Plan())
    if FilesHash(ChainCode) != Info["chains_code"] or Info["scoring"] != FilesHash(list(Info["scoring"])):
        raise ValueError("Изменились условия перевода")
    Runtime = Protocol()
    for Version in ("v5", "v6"):
        Choice = Info["versions"]["test"][Version]
        if Provenance(Choice["model"], [Choice["mode"]]) != Info["flow_models"][Version]:
            raise ValueError(Version)
        Needed = [Name for Name in Ids if not (Output / f"{Version}-{Name}.json").exists()]
        if not Needed:
            continue
        Session = SteadyLive() if Version == "v5" else Simultaneous(LiveConfig())
        Translator = Session.Translator if Version == "v6" else Session.Translation
        Prepare(Translator)
        for I, Name in enumerate(Needed, 1):
            Sound = Audio(Folder / f"{Name}.wav", threading.Event())
            if len(Sound) != Timing()[Name]["size"]:
                raise ValueError(Name)
            Label = f"{Version} {Name} {I}/{len(Needed)}"
            Before = Count(Translator)
            Data = TranslateFile(Sound, Session, Version == "v6", Label)
            Data["vocabulary"] = Runtime
            Data["unknown_pieces"] = Count(Translator) - Before
            Data["version"] = Version
            Data["name"] = Name
            Data["decision"] = Digest(Reports / "decision.json")
            Data["captured"] = Version == "v6" and Session.Fast != None
            Save(Output / f"{Version}-{Name}.json", Data)
            print(Label, "завершён", len(Data["rows"]), "фрагментов", round(Data["compute"], 3), "с", flush = True)
        Translator = None
        Session = None
        gc.collect()
        torch.cuda.empty_cache()


def Scores():
    Files = Protocol()
    Table = Report()
    Counts = {}
    for Version in ["v5", "v6"]:
        Counts[Version] = {}
        for Name in Ids:
            Data = Read(Output / f"{Version}-{Name}.json")
            Counts[Version][Name] = Data["unknown_pieces"]
    Save(Output / "prefix.json", {"protocol": Files, "unknown_pieces": Counts})
    WriteTable(Output / "comparison.csv", Table)
    Save(Output / "comparison.json", Table)


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--scores", action = "store_true")
    Args = Parser.parse_args()
    if not Args.scores:
        Run()
    Scores()
