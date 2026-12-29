import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from xturing.datasets.instruction_dataset import (
    InstructionDatasetMeta,
    ListPromptTemplate,
)
from xturing.engines.causal import CausalEngine
from xturing.preprocessors.instruction_collator import InstructionDataCollator
from xturing.preprocessors.preference_collator import PreferenceDataCollator
from xturing.preprocessors.text_collator import TextDataCollator

WORDS = "<pad> <eos> p1 p2 p3 p4 a1 a2 a3".split()


def make_tokenizer(padding_side):
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="<pad>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        padding_side=padding_side,
    )


def words(ids):
    return " ".join(WORDS[i] for i in ids)


def trained_tokens(collator, samples):
    """Run one training step, and return the tokens each row's loss is computed
    on together with the loss."""
    config = GPT2Config(
        vocab_size=len(WORDS), n_positions=16, n_embd=8, n_layer=1, n_head=1
    )
    engine = CausalEngine(model=GPT2LMHeadModel(config), tokenizer=collator.tokenizer)
    seen = []
    compute_loss = engine.loss_fct.forward

    def record(input, target, mask=None):
        if mask is None:
            mask = torch.ones_like(target)
        for row, keep in zip(target, mask.bool()):
            seen.append(words(row[keep].tolist()))
        return compute_loss(input, target, mask)

    engine.loss_fct.forward = record
    loss = engine.training_step(collator(samples))
    return seen, loss


@pytest.fixture(params=["right", "left"])
def tokenizer(request):
    return make_tokenizer(request.param)


def test_instruction_mask_trains_on_the_answer_only(tokenizer):
    collator = InstructionDataCollator(tokenizer, 16)
    seen, _ = trained_tokens(
        collator,
        [
            {"instruction": "p1", "text": "p2 p3", "target": "a1 a2"},
            {"instruction": "p4", "text": "p2", "target": "a3"},
        ],
    )
    assert seen == ["a1 a2 <eos>", "a3 <eos>"]


def test_infix_instruction_mask_trains_on_the_answer_only(tokenizer):
    meta = InstructionDatasetMeta(infix_instruction=True)
    collator = InstructionDataCollator(tokenizer, 16, meta)
    seen, _ = trained_tokens(
        collator,
        [
            {"instruction": "p1 {text} p2 {target} p3", "text": "p4", "target": "a1"},
            {"instruction": "{text} p2 {target}", "text": "p4", "target": "a2 a3"},
        ],
    )
    assert seen == ["a1 <eos>", "a2 a3 <eos>"]


def test_prompt_template_mask_trains_on_the_answer_only(tokenizer):
    template = ListPromptTemplate(
        "p1 {instruction} p2 {text}", input_variables=["instruction", "text"]
    )
    collator = InstructionDataCollator(
        tokenizer, 16, InstructionDatasetMeta(list_prompt_template=template)
    )
    seen, _ = trained_tokens(
        collator,
        [
            {"instruction": "p3", "text": "p4 p4", "target": "a1 a2"},
            {"instruction": "p3", "text": "p4", "target": "a3"},
        ],
    )
    assert seen == ["a1 a2 <eos>", "a3 <eos>"]


def test_text_with_target_mask_trains_on_the_target_only(tokenizer):
    seen, _ = trained_tokens(
        TextDataCollator(tokenizer, 16),
        [{"text": "p1 p2", "target": "a1 a2"}, {"text": "p3", "target": "a3"}],
    )
    assert seen == ["a1 a2 <eos>", "a3 <eos>"]


def test_text_without_target_mask_trains_on_the_whole_text(tokenizer):
    seen, _ = trained_tokens(
        TextDataCollator(tokenizer, 16), [{"text": "p1 p2 p3"}, {"text": "p4"}]
    )
    assert seen == ["p2 p3 <eos>", "<eos>"]


def test_mask_stays_in_line_when_truncated(tokenizer):
    seen, _ = trained_tokens(
        InstructionDataCollator(tokenizer, 5),
        [{"instruction": "p1", "text": "p2", "target": "a1 a2 a3"}],
    )
    assert seen == ["a1 a2 <eos>"]

    seen, _ = trained_tokens(
        TextDataCollator(tokenizer, 4),
        [{"text": "p1", "target": "a1 a2 a3"}, {"text": "p2", "target": "a3"}],
    )
    assert seen == ["a1 a2 <eos>", "a3 <eos>"]


def test_batch_with_nothing_to_learn_has_zero_loss(tokenizer):
    seen, loss = trained_tokens(TextDataCollator(tokenizer, 16), [{"text": ""}])
    assert seen == [""]
    assert loss.item() == 0
    loss.backward()


def test_preference_labels_cover_the_response_only(tokenizer):
    batch = PreferenceDataCollator(tokenizer, 16)(
        [
            {"prompt": "p1 p2", "chosen": "a1 a2", "rejected": "a3"},
            {"prompt": "p3", "chosen": "a3", "rejected": "a1 a2"},
        ]
    )
    for name, expected in {
        "chosen_labels": ["a1 a2 <eos>", "a3 <eos>"],
        "rejected_labels": ["a3 <eos>", "a1 a2 <eos>"],
    }.items():
        assert [words(row[row != -100].tolist()) for row in batch[name]] == expected
