import argparse
import json
import threading
import time

from stream import Root, Speech, Rate, Audio, torch
from commit import Files
from silero_vad import load_silero_vad, get_speech_timestamps

Data = Root / "data" / "fleurs"


def Manifest(Split):
    return [{"id": Id} for Id in Files(Split)]


def Save(Path, Value):
    Temporary = Path.with_suffix(".partial")
    Temporary.write_text(json.dumps(Value, ensure_ascii = False), encoding = "utf-8")
    Temporary.replace(Path)


def Samples(Row, Split):
    return torch.from_numpy(Audio(Data / Split / (Row["id"] + ".wav"), threading.Event()))


def Bounds(X, Vad):
    Normalized = torch.nn.functional.layer_norm(X, X.shape)
    Intervals = get_speech_timestamps(Normalized, Vad, sampling_rate = Rate)
    if not Intervals:
        return 0, len(X)
    return Intervals[0]["start"], Intervals[-1]["end"]


def Progress(Done, Total, Started):
    Elapsed = time.monotonic() - Started
    Left = Elapsed * (Total - Done) / max(1, Done)
    print(f"{Done}/{Total}   {100 * Done / Total:.1f}%   {Elapsed:.1f} с   {Done / max(0.01, Elapsed):.2f} зап./с   Осталось {Left:.0f} с", flush = True)


@torch.inference_mode()
def Decode(Engine, Waves):
    Model = Engine.model
    Lengths = torch.tensor([len(Wave) for Wave in Waves])
    Batch = torch.nn.utils.rnn.pad_sequence(Waves, batch_first = True)
    Features, Lengths = Model.preprocessor(Batch, Lengths)
    Language = Model.encode_language("en", len(Waves))
    Encoded, Lengths = Model.encoder(Features, Lengths, chunk_size = Engine._chunk_size,
                                     left_context = Engine._left_context, lang_embedding = Language)
    if Model.language_fusion != None:
        Encoded = Model.language_fusion(Encoded, Language)
    Decoding = Model.decodings["e2e"]
    Decoded = Decoding.decode(Model.heads["e2e"], Encoded, Lengths)
    Traces = []
    for Wave, (Text, Tokens, Frames) in zip(Waves, Decoded):
        Trace = []
        End = len(Wave)
        for Index, Frame in enumerate(Frames):
            Ready = (Frame // Engine._chunk_size + 1) * Engine.future_context_ms * Rate // 1000
            Ready += Engine._nfft - Engine._hop
            Ready = min(End, Ready)
            Prefix = Decoding.tokenizer.decode(Tokens[:Index + 1]).rstrip("\ufffd").strip()
            if Trace and Trace[-1][0] == Ready:
                Trace.pop()
            Trace.append([Ready, Prefix])
        if not Trace:
            Trace.append([End, ""])
        if Trace[-1][0] != End:
            Trace.append([End, Text.strip()])
        Traces.append(Trace)
    return Traces


def Verify(Engine, Wave, Trace):
    Engine.reset_state()
    Engine.word_timestamps = False
    Text = ""
    Start = 0
    for End, Prefix in Trace:
        Result = Engine.transcribe_partial(Wave[Start:End], final = End == len(Wave))
        Text += Result["e2e"].text
        if Text.strip() != Prefix:
            print("Различие", End, repr(Text.strip()), repr(Prefix), flush = True)
            return False
        Start = End
    return True


def Main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument("--split", choices = ["dev", "test"], default = "dev")
    Parser.add_argument("--context", type = int, default = 320)
    Parser.add_argument("--batch", type = int, default = 8)
    Parser.add_argument("--count", type = int, default = 0)
    Parser.add_argument("--threads", type = int, default = 5)
    Parser.add_argument("--verify", type = int, default = 2)
    Args = Parser.parse_args()
    Rows = Manifest(Args.split)
    if Args.count > 0:
        Rows = Rows[:Args.count]
    Folder = Root / "results" / f"speech-{Args.split}-{Args.context}"
    Folder.mkdir(exist_ok = True, parents = True)
    Todo = []
    for Row in Rows:
        if not (Folder / (Row["id"] + ".json")).is_file():
            Todo.append(Row)
    if not Todo:
        return
    Vad = load_silero_vad()
    Recognizer = Speech()
    Engine = Recognizer.load()
    Engine.set_language("en")
    Engine.set_future_context_ms(Args.context)
    torch.set_num_threads(Args.threads)
    print(Engine.future_context_ms, Engine._nfft, Engine._hop, Engine._frame_ms, Engine._chunk_size, flush = True)
    Started = time.monotonic()
    for Index in range(0, len(Todo), Args.batch):
        Group = Todo[Index:Index + Args.batch]
        Waves = []
        for Row in Group:
            X = Samples(Row, Args.split)
            Start, End = Bounds(X, Vad)
            Waves.append(X[Start:End])
            Row["start"] = Start
            Row["length"] = End - Start
        Results = Decode(Engine, Waves)
        for Number, (Row, Wave, Trace) in enumerate(zip(Group, Waves, Results)):
            if Number + Index < Args.verify:
                if not Verify(Engine, Wave, Trace):
                    raise ValueError("Пакетное и потоковое распознавание различаются")
                print(Row["id"], Trace[-1], flush = True)
            Save(Folder / (Row["id"] + ".json"), {"start": Row["start"], "length": Row["length"], "trace": Trace})
        Progress(Index + len(Group), len(Todo), Started)


if __name__ == "__main__":
    Main()
