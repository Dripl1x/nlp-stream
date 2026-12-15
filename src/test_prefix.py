import argparse

from speech_policy import Translate
from live_prefix import Count, Prepare


def Check(Device):
    Prefix = "qi и qj"
    Known = ["▁", "q", "i", "▁и", "▁", "<unk>"]
    Pairs = [("The two values are equal.", Prefix),
             ("The first and second variables differ by one unit.", Prefix)]
    for Name in ("base", "start100"):
        Model = Translate(Name, Device = Device)
        Control = [("The moon is round.", "Луна")]
        Before = Model.Batch(Control, True)[0].Part.hypotheses
        Prepare(Model)
        for Final in [False, True]:
            try:
                Answers = Model.Batch(Pairs, Final)
            except ValueError as Error:
                raise AssertionError(f"{Name}: не удалось продолжить фразу с qj") from Error
            for Answer in Answers:
                if Answer.Start != 6 or not Answer.Part.hypotheses:
                    raise AssertionError("Потеряно начало")
                for Tokens in Answer.Part.hypotheses:
                    if Tokens[:6] != Known:
                        raise AssertionError("Нарушена последовательность токенов")
                Options, Features = Answer.Pick("both")
                if not Options or "<unk>" in Options[0]:
                    raise AssertionError("Неизвестный токен попал в продолжение")
        if Count(Model) != 4:
            raise AssertionError("Проверить учёт неизвестных фрагментов")
        if Model.Batch(Control, True)[0].Part.hypotheses != Before:
            raise AssertionError("Изменился перевод обычной фразы")
        print(Name, Device, "короткий и длинный вход, промежуточный и окончательный перевод проверены")


if __name__ == "__main__":
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--device", default = "cpu", choices = ["cpu", "cuda"])
    Check(Parser.parse_args().device)
