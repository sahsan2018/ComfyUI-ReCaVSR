"""Private Torch-specific transfer operations. Imported without loading Torch."""


class TorchTransfers:
    """One private copy stream; the Writer owns the slot ledger and lifetimes."""

    def __init__(self, device, width, height, chunk):
        import torch

        self.torch = torch
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.type == "cpu":
            device = torch.device("cpu")
        self.device = device
        self.cuda = device.type == "cuda"
        self.device_key = device.index if self.cuda else None
        self.shape = (chunk, height, width, 3)
        self.stream = None

    def allocate(self):
        return self.torch.empty(self.shape, dtype=self.torch.uint8, device="cpu",
                                pin_memory=self.cuda)

    def start(self):
        if self.cuda:
            self.stream = self.torch.cuda.Stream(device=self.device)

    def validate(self, frames):
        if (not self.torch.is_tensor(frames) or frames.dtype != self.torch.uint8
                or frames.ndim != 4 or tuple(frames.shape[1:]) != self.shape[1:]
                or not 1 <= len(frames) <= self.shape[0] or frames.device != self.device):
            raise ValueError("ReCaVSR: Writer expects 1 to chunk RGB8 frames of the configured size and device.")
        return len(frames)

    def copy(self, slot):
        frames = slot.source
        if self.cuda:
            cuda = self.torch.cuda
            slot.ready = cuda.Event()
            slot.ready.record(cuda.current_stream(frames.device))
            with cuda.stream(self.stream):
                # A raising native call can already have queued work. Keep both
                # tensors and the stream until completion has positive evidence.
                slot.possible = True
                self.stream.wait_event(slot.ready)
                slot.buffer[:slot.count].copy_(frames, non_blocking=True)
                slot.done = cuda.Event()
                slot.done.record(self.stream)
            frames.record_stream(self.stream)
        else:
            slot.buffer[:slot.count].copy_(frames)

    def wait(self, slot):
        if self.cuda:
            slot.done.synchronize()

    def array(self, slot):
        return slot.buffer[:slot.count].numpy()

    def settle(self):
        """Exceptional path only, including copies without a recorded event."""
        if self.cuda:
            self.stream.synchronize()
