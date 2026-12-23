import os
import warnings

import pytest
import torch

warnings.filterwarnings("ignore", message="At least one mel filter has all zero values")


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def slow_enabled() -> bool:
    return os.environ.get("SOUNDNCA_SLOW") == "1"


slow = pytest.mark.skipif(not slow_enabled(), reason="set SOUNDNCA_SLOW=1 (downloads weights/datasets)")

# A tiny randomly initialised AST with the real input geometry (128 mels, 1024 frames, 16x16
# patches, stride 10): exercises every shape/convention path without the 350 MB download.
TINY_AST = dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64)

# Tiny randomly initialised stage-2 networks with the real input geometry.
TINY_CLAP = dict(
    audio_config=dict(depths=[1, 1, 1, 1], num_attention_heads=[1, 1, 1, 1], patch_embeds_hidden_size=8,
                      hidden_size=64, projection_hidden_size=32),
    text_config=dict(vocab_size=100, hidden_size=16, num_hidden_layers=1, num_attention_heads=1,
                     intermediate_size=16, max_position_embeddings=64, projection_hidden_size=32),
    projection_dim=16,
)
TINY_PANNS = dict(checkpoint=None, widths=(4, 8, 8, 16, 16, 32), n_classes=5)
TINY_VOCOS = dict(checkpoint=None, dim=32, intermediate_dim=48, num_layers=2, circular_pad=16)
