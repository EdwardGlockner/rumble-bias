"""BiasedTranscriber._run_biased end to end on a stub model: no checkpoint, no GPU.

The stub "hears" `hello monro` in every clip. The glossary holds "monroe", whose second token the stub ranks
just below the one it picks, so a bias of 2 flips it. The CTC head is set up to hear both tokens of "monroe".
"""

import numpy as np
import pytest
import torch
from rumblex.transcriber import EOS_ID
from rumblex.vad import SpeechChunk

from rumble_bias.ctc_spotter import BLANK
from rumble_bias.decoder import BiasConfig, BiasedTranscriber, Glossary, check_token_ids
from rumble_bias.logits_processor import ASR_TEXT_ID, FIRST_SPECIAL_ID

AUDIO, HELLO, MON, ROE, RO, ZE, BRA = 5, 20, 10, 11, 12, 40, 41
PIECES = {HELLO: " hello", MON: " mon", ROE: "roe", RO: "ro", ZE: " ze", BRA: "bra"}
WORDS = {" monroe": [MON, ROE], "monroe": [30, ROE], " zebra": [ZE, BRA], "zebra": [31, BRA]}
FRAMES = 3


def encode(text: str) -> list[int]:
    return WORDS.get(text) or WORDS[text.lower()]


class Inputs(dict):
    def to(self, device, dtype=None):
        return self


class Processor:
    def __init__(self):
        self.calls = []

    def apply_transcription_request(self, audio, language=None, prompt=None):
        self.calls.append({"language": language, "prompt": prompt})
        prefix = [1] + [AUDIO] * FRAMES + ([2, ASR_TEXT_ID] if language else [2])
        n = len(audio)
        return Inputs(
            input_ids=torch.tensor([prefix] * n),
            input_features=torch.ones(n, 2, 4),
            input_features_mask=torch.ones(n, 4),
        )


class Tokenizer:
    vocab_size = FIRST_SPECIAL_ID

    def convert_tokens_to_ids(self, token):
        return {"<asr_text>": ASR_TEXT_ID}[token]

    def decode(self, ids, **kwargs):
        return "".join(PIECES[i] for i in ids)


class Config:
    audio_token_id = AUDIO


class Model:
    """Greedy generate() over a fixed script: hello, mon, then "ro" just ahead of "roe", then the end."""

    config = Config()
    script = ({HELLO: 5.0}, {MON: 5.0}, {RO: 5.0, ROE: 4.0}, {EOS_ID: 5.0})

    def __init__(self, tower, states):
        self.tower, self.states = tower, states

    def generate(self, input_ids, max_new_tokens, logits_processor=None, **kwargs):
        assert kwargs["num_beams"] == 1 and kwargs["do_sample"] is False
        self.tower.ln_post(self.states.repeat(input_ids.shape[0], 1))  # the prefill's one encoder pass
        ids = input_ids
        for step in self.script[:max_new_tokens]:
            scores = torch.full((ids.shape[0], BLANK + 10), -10.0)
            for tok, s in step.items():
                scores[:, tok] = s
            for proc in logits_processor or []:
                scores = proc(ids, scores)
            ids = torch.cat([ids, scores.argmax(-1, keepdim=True)], dim=1)
        return ids


class Tower:
    def __init__(self):
        self.ln_post = torch.nn.Identity()


class Head:
    """A CTC head that hears MON, ROE, blank on the three frames."""

    def __init__(self):
        self.weight = torch.zeros(BLANK + 1, 3)
        for dim, tok in enumerate((MON, ROE, BLANK)):
            self.weight[tok, dim] = 20.0
        self.bias = torch.zeros(BLANK + 1)


@pytest.fixture
def tr():
    t = object.__new__(BiasedTranscriber)
    t.device, t.dtype, t.batch_size = torch.device("cpu"), torch.float32, 4
    t.processor, t.tokenizer, t.audio_tower, t.ctc = Processor(), Tokenizer(), Tower(), Head()
    t.model = Model(t.audio_tower, torch.eye(3))
    t.word_start = np.zeros(FIRST_SPECIAL_ID, dtype=bool)
    t.word_start[[HELLO, MON, ZE]] = True
    t.timing = {"spot_s": 0.0, "generate_s": 0.0, "processor_s": 0.0, "first_pass_s": 0.0}
    return t


def run(tr, mode, glossaries, language="English", **kw):
    audio = np.zeros(32000, dtype=np.float32)
    chunks = [SpeechChunk(0, 16000), SpeechChunk(16000, 32000)]
    return tr.transcribe_biased(
        audio, chunks, glossaries, BiasConfig(mode, alpha=2.0, **kw), language=language
    )


def test_unbiased_decoding_with_a_forced_language(tr):
    out = run(tr, "none", None, language="nl")
    assert [r.transcript.text for r in out] == ["hello monro", "hello monro"]
    assert [r.transcript.language for r in out] == ["Dutch", "Dutch"]
    assert tr.processor.calls == [{"language": "Dutch", "prompt": None}]


def test_static_bias_only_on_the_clip_with_a_glossary(tr):
    gloss = Glossary(["monroe", "zebra"], encode)
    out = run(tr, "static", [gloss, None], repeat_decay=0.0, eos_guard=True, abandon_decay=0.5)
    assert [r.transcript.text for r in out] == ["hello monroe", "hello monro"]
    assert out[0].transcript.token_ids == [HELLO, MON, ROE]


def test_gate_shortlists_what_the_ctc_head_hears(tr):
    out = run(tr, "ctc", Glossary(["monroe", "zebra"], encode), tau=float("inf"))
    assert [r.transcript.text for r in out] == ["hello monroe", "hello monroe"]
    assert [t for t, _ in out[0].spots] == ["monroe"] and abs(out[0].spots[0][1]) < 1e-3
    assert tr.timing["spot_s"] > 0 and tr.timing["generate_s"] > 0


def test_gate_leaves_a_word_alone_that_the_ctc_head_does_not_hear(tr):
    tr.ctc.weight[ROE, 1], tr.ctc.weight[RO, 1] = 0.0, 20.0  # the head hears "ro" there
    out = run(tr, "ctc", Glossary(["monroe"], encode), tau=float("inf"))
    assert out[0].transcript.text == "hello monro" and out[0].spots == []


def test_two_pass_adds_the_near_spelling_from_the_first_pass(tr):
    tr.ctc.weight[ROE, 1], tr.ctc.weight[RO, 1] = 0.0, 20.0  # the gate alone would miss it
    out = run(tr, "two_pass", Glossary(["monroe", "zebra"], encode), tau=float("inf"))
    assert out[0].transcript.text == "hello monroe"
    assert [t for t, _ in out[0].spots] == ["monroe"]
    assert tr.timing["first_pass_s"] > 0
    assert len(tr.processor.calls) == 2


def test_prompt_mode_passes_the_terms_and_no_bias(tr):
    out = run(tr, "prompt", Glossary(["monroe", "zebra"], encode), prompt_max=1)
    assert tr.processor.calls[-1]["prompt"] == ["monroe", "monroe"]
    assert out[0].transcript.text == "hello monro"


def test_language_is_detected_when_not_forced(tr):
    tr._decode_special = lambda ids: "language English"
    tr.model.script = [{7: 5.0}, {ASR_TEXT_ID: 5.0}, {MON: 5.0}, {RO: 5.0, ROE: 4.0}, {EOS_ID: 5.0}]
    out = run(tr, "static", Glossary(["monroe"], encode), language=None)
    assert out[0].transcript.language == "English"
    assert out[0].transcript.text == "monroe"  # biased from <asr_text> on, bare first token included


def test_token_ids_are_checked_against_the_checkpoint():
    check_token_ids(Tokenizer(), BLANK + 1)
    with pytest.raises(ValueError, match="CTC blank"):
        check_token_ids(Tokenizer(), BLANK + 5)
