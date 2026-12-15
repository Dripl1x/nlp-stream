from cadence import Positions
from graph_speech import Greedy
from relisten import Positions as Regular
from stream import Rate, torch


class AudioGraph:
    @torch.inference_mode()
    def __init__(self, Model, Size, Stream):
        self.Signal = torch.zeros((1, Size), device = Model._device)
        self.Length = self.Signal.new_full((1,), Size, dtype = torch.long)
        Current = torch.cuda.current_stream(Model._device)
        Stream.wait_stream(Current)
        with torch.cuda.stream(Stream):
            Model(self.Signal, self.Length, language = "en")
        Stream.synchronize()
        self.Graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.Graph, stream = Stream):
            Encoded, Count = Model(self.Signal, self.Length, language = "en")
            self.Output = Encoded.float(), Count
        Current.wait_stream(Stream)

    @torch.inference_mode()
    def Run(self, Wave):
        self.Signal[0].copy_(Wave)
        self.Graph.replay()
        return self.Output


class Captured(Greedy):
    def __init__(self, Recognizer, Bundle = 8):
        super().__init__(Recognizer, Bundle = Bundle)
        self.Audio = {}

    @torch.inference_mode()
    def Warm(self, Burst, N):
        self.Speech(torch.zeros(Rate))
        Stream = torch.cuda.Stream(device = self.Device)
        Points = Positions(20 * Rate) if Burst else Regular(20 * Rate)
        for Size in Points[:N]:
            if torch.cuda.mem_get_info(self.Device)[0] < 1536 * (2 ** 20):
                break
            self.Audio[Size] = AudioGraph(self.Model, Size, Stream)
            self.Audio[Size].Run(torch.zeros(Size))
        torch.cuda.synchronize(self.Device)

    def Encode(self, Wave):
        if len(Wave) in self.Audio:
            return self.Audio[len(Wave)].Run(Wave)
        return super().Encode(Wave)
