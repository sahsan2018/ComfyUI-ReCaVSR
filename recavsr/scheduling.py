"""CPU-only geometry and temporal block scheduling shared by the model and I/O paths."""
import math

PREFIX_LATENTS, BODY_LATENTS = 6, 2  # latent frames per block; the first block is longer
PREFIX_FRAMES, BODY_FRAMES = 21, 8  # the RGB frames those blocks cover (1 + 4 * (T - 1))
STRIDE = 32  # pixels per token: the VAE's 16 and the 2x2 patch


def scaled_size(height, width, scale):
    """Each dimension scaled and rounded half up, as the reference does."""
    return math.floor(height * scale + 0.5), math.floor(width * scale + 0.5)


def padded_size(height, width):
    return height + (-height) % STRIDE, width + (-width) % STRIDE


def block_schedule(total):
    """(first frame, valid frames, block length): 21 frames, then 8 at a time; the last block is padded."""
    start = 0
    while start < total:
        block = PREFIX_FRAMES if start == 0 else BODY_FRAMES
        valid = min(block, total - start)
        yield start, valid, block
        start += valid
