import math
import queue
import threading
import time

import numpy as np
import pyaudiowpatch as AudioDevice
from scipy.signal import resample_poly

from stream import Packet, Rate


def Loopback(Host):
    Device = Host.get_default_wasapi_loopback()
    if not Device["isLoopbackDevice"]:
        raise RuntimeError("Выбранное устройство не поддерживает захват звука системы")
    Frequency = int(Device["defaultSampleRate"])
    Channels = int(Device["maxInputChannels"])
    Host.is_format_supported(Frequency, input_device = Device["index"],
                             input_channels = Channels, input_format = AudioDevice.paFloat32)
    return Device, Frequency, Channels


def Convert(Data, Frequency, Channels):
    Block = np.frombuffer(Data, dtype = np.float32).reshape(-1, Channels)
    Mono = Block.mean(axis = 1)
    if Frequency != Rate:
        Divisor = math.gcd(Rate, Frequency)
        Mono = resample_poly(Mono, Rate // Divisor, Frequency // Divisor)
    return Mono.astype(np.float32, copy = False)


def Capture(Stop):
    with AudioDevice.PyAudio() as Host:
        Device, Frequency, Channels = Loopback(Host)
        Size = round(Frequency * 0.04)
        Input = Host.open(format = AudioDevice.paFloat32, channels = Channels,
                          rate = Frequency, input = True, input_device_index = Device["index"],
                          frames_per_buffer = Size * 4)
        Last = time.monotonic()
        try:
            while not Stop.is_set():
                Available = Input.get_read_available()
                if Available > Frequency * 3:
                    raise RuntimeError("Перевод отстаёт от звука. Закройте лишние задачи и повторите.")
                if Available >= Size:
                    Data = Input.read(Size, exception_on_overflow = True)
                    Last = time.monotonic()
                    yield Convert(Data, Frequency, Channels)
                elif time.monotonic() - Last > 0.1:
                    Last = time.monotonic()
                    yield np.zeros(Rate // 10, dtype = np.float32)
                else:
                    Stop.wait(0.01)
        finally:
            Input.close()


def Feed(Frames, Closed):
    try:
        for Frame in Capture(Closed):
            if Frames.qsize() >= 75:
                raise RuntimeError("Перевод отстаёт от звука больше чем на три секунды.")
            Frames.put(Frame)
    except Exception as Error:
        Frames.put(Error)


def SystemFrames(Stop):
    Frames = queue.Queue()
    Closed = threading.Event()
    Reader = threading.Thread(target = Feed, args = (Frames, Closed), daemon = True)
    Reader.start()
    try:
        while not Stop.is_set():
            try:
                Frame = Frames.get(timeout = 0.1)
            except queue.Empty:
                continue
            if isinstance(Frame, Exception):
                raise Frame
            yield Frame
    finally:
        Closed.set()
        Reader.join(timeout = 1)


def Segments(Frames, Offset = 0, Adaptive = True):
    Size = Packet + Offset
    Buffer = np.empty(0, dtype = np.float32)
    Before = np.empty(0, dtype = np.float32)
    Elapsed = 0
    Quiet = 0
    Peak = 0
    Noise = 0
    Recent = []
    Calibrated = False
    for Frame in Frames:
        Energy = np.sqrt(np.mean(Frame * Frame))
        Threshold = 0.0007
        if Adaptive:
            Peak = max(Energy, 0.96 * Peak)
            Recent = Recent[-5:] + [Energy]
            if not Calibrated and len(Recent) == 6 and max(Recent) < 0.0007 and max(Recent) <= 1.15 * min(Recent):
                Noise = sum(Recent) / 6
                Calibrated = True
            Threshold = min(0.0007, max(0.00006, 0.04 * Peak, 1.14 * Noise))
        if Elapsed == 0:
            Start = 0.0007
            if Adaptive and len(Before) >= Rate // 10:
                Start = min(0.0007, max(0.00015, 2.5 * Noise))
            if Energy < Start:
                Noise = 0.75 * Noise + 0.25 * Energy
                if len(Before) >= Rate // 10:
                    Calibrated = True
                Before = np.concatenate((Before, Frame))[-Rate // 5:]
                continue
            Buffer = Before
            Elapsed = len(Before)
            Before = np.empty(0, dtype = np.float32)
        Elapsed += len(Frame)
        Buffer = np.concatenate((Buffer, Frame))
        if Energy < Threshold:
            Quiet += len(Frame)
        else:
            Quiet = 0
            Noise = min(Noise, Energy)
        End = Quiet >= 0.72 * Rate
        if Elapsed >= 10 * Rate and Quiet >= 0.2 * Rate:
            End = True
        if Elapsed >= 20 * Rate:
            End = True
        while len(Buffer) > Size:
            yield Buffer[:Size], False
            Buffer = Buffer[Size:]
            Size = Packet
        if End:
            yield Buffer, True
            Size = Packet + Offset
            Buffer = np.empty(0, dtype = np.float32)
            Elapsed = 0
            Quiet = 0
            Peak = 0
            Noise = Energy
            Calibrated = True
    if len(Buffer) > 0:
        yield Buffer, True
