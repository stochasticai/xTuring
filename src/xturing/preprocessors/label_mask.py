from typing import List

import torch
import torch.nn.functional as F


def pad_label_masks(
    label_masks: List[List[bool]], length: int, padding_side: str = "right"
) -> torch.Tensor:
    """Pad label masks on the side the tokenizer pads the input ids on."""
    padded = []

    for label_mask in label_masks:
        missing = length - len(label_mask)
        padding = (missing, 0) if padding_side == "left" else (0, missing)
        padded.append(F.pad(torch.tensor(label_mask), padding, value=False))

    return torch.stack(padded)
