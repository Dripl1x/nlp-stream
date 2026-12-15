from stream import torch


class Greedy:
    def __init__(self, Recognizer, Capacity = 1024, Bundle = 8):
        self.Recognizer = Recognizer
        self.Model = Recognizer.load().model
        self.Head = self.Model.heads["e2e"]
        self.Decode = self.Model.decodings["e2e"]
        self.Blank = self.Decode.blank_id
        self.Maximum = self.Decode.max_symbols
        self.Bundle = Bundle
        self.Capacity = Capacity
        self.Window = 8
        self.Device = self.Model._device
        self.Graph = None

    def Clear(self):
        self.Previous.fill_(self.Blank)
        self.Position.zero_()
        self.Repeats.zero_()
        self.Hidden.zero_()
        self.Cell.zero_()

    def Steps(self):
        Spoken = []
        Last, Offset, Used = self.Previous, self.Position, self.Repeats
        Hidden, Cell = self.Hidden, self.Cell
        Decoder = self.Head.decoder
        for I in range(self.Bundle):
            Embedding = Decoder.embed(Last.view(1, 1))
            Embedding = Embedding.masked_fill(Last.eq(self.Blank), 0)
            Prediction, (H, C) = Decoder.lstm(Embedding, (Hidden, Cell))
            Frames = Offset + self.Offsets
            Window = self.Encoded.index_select(1, Frames.clamp_max(self.Capacity - 1))
            Candidates = self.Head.joint.joint(Window, Prediction).reshape(self.Window, -1).argmax(-1)
            Valid = (Frames < self.Length) & (Candidates != self.Blank)
            Shift = torch.where(Valid, self.Offsets, self.Window).min().view(1)
            Found = Shift < self.Window
            Chosen = Candidates.gather(0, Shift.clamp_max(self.Window - 1))
            Times = torch.where(Shift == 0, Used + 1, 1)
            Advance = Found & (Times >= self.Maximum)
            Offset = Offset + Shift + Advance.long()
            Used = torch.where(Found & ~Advance, Times, 0)
            Hidden = torch.where(Found, H, Hidden)
            Cell = torch.where(Found, C, Cell)
            Last = torch.where(Found, Chosen, Last)
            Spoken.append(torch.where(Found, Last, self.Blank))
        self.Position.copy_(Offset)
        self.Previous.copy_(Last)
        self.Repeats.copy_(Used)
        self.Hidden.copy_(Hidden)
        self.Cell.copy_(Cell)
        self.Output.copy_(torch.cat(Spoken + [Offset]))

    @torch.inference_mode()
    def Prepare(self, Encoded):
        self.Encoded = Encoded.new_zeros(1, self.Capacity, Encoded.shape[1])
        self.Offsets = torch.arange(self.Window, device = self.Device)
        Base = torch.zeros(1, dtype = torch.long, device = self.Device)
        self.Previous = Base.clone()
        self.Position = Base.clone()
        self.Repeats = Base.clone()
        self.Length = Base + 2
        Rnn = self.Head.decoder.lstm
        self.Hidden = Rnn.weight_ih_l0.new_zeros((Rnn.num_layers, 1, Rnn.hidden_size))
        self.Cell = torch.zeros_like(self.Hidden)
        self.Output = Base.new_empty(self.Bundle + 1)
        Stream = torch.cuda.Stream(device = self.Device)
        Stream.wait_stream(torch.cuda.current_stream(self.Device))
        with torch.cuda.stream(Stream):
            for I in range(3):
                self.Clear()
                self.Steps()
            self.Clear()
        Stream.synchronize()
        Graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(Graph, stream = Stream):
            self.Steps()
        torch.cuda.current_stream(self.Device).wait_stream(Stream)
        self.Graph = Graph

    @torch.inference_mode()
    def Tokens(self, Encoded, Count):
        Steps = Encoded.shape[-1]
        if Steps > self.Capacity or Encoded.shape[0] != 1:
            raise ValueError("Размер сигнала не подходит для ускоренного распознавания")
        if self.Graph == None:
            self.Prepare(Encoded)
        self.Clear()
        self.Encoded[:, :Steps].copy_(Encoded.transpose(1, 2))
        self.Length.copy_(Count.reshape(1))
        Result = []
        for I in range(0, Steps * (self.Maximum + 1) + 1, self.Bundle):
            self.Graph.replay()
            Data = self.Output.tolist()
            Result.extend(Value for Value in Data[:-1] if Value != self.Blank)
            if Data[-1] >= Steps:
                return Result
        raise RuntimeError("Распознавание не завершилось")

    @torch.inference_mode()
    def Encode(self, Wave):
        X = Wave.unsqueeze(0).to(self.Device)
        Size = torch.tensor([len(Wave)], device = self.Device)
        Encoded, Count = self.Model(X, Size, language = "en")
        return Encoded.float(), Count

    @torch.inference_mode()
    def Speech(self, Wave):
        Encoded, Count = self.Encode(Wave)
        if Encoded.shape[-1] > self.Capacity:
            return self.Decode.decode(self.Head, Encoded, Count)[0][0].strip()
        Tokens = self.Tokens(Encoded, Count)
        return self.Decode.tokenizer.decode(Tokens).strip()
