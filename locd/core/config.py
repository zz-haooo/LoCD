"""Configuration dataclasses for the LoCD pipeline.

``InLoopRewriteBuilder`` fills these from the trainer config. Generation
follows ``actor_rollout_ref.rollout.*`` (attribution is greedy).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Scene taxonomy shared by prompts/registry.py, data/verifiers and the builder.
SCENES = ("math", "code", "webshop", "alfworld")


@dataclass
class AttributorConfig:
    scene: str = "math"                     # one of SCENES
    max_states: int = 3                     # K: cap number of (state,hint) per trajectory
    fuzzy_threshold: float = 0.8            # min ratio to accept a fuzzy quote match
    min_quote_chars: int = 4                # ignore spans shorter than this
    # Ask the attributor to skip hints that would not change the student's behaviour.
    counterfactual_filter: bool = False     # set from trainer.attr_counterfactual_filter


@dataclass
class RewriteConfig:
    inject_hint: bool = True  # conditions generation only; never part of the target
    scene: str = "math"                     # one of SCENES
    # user_turn: hint appended to the user message (default).
    # assistant_note / extra_user: alternative placements.
    hint_injection: str = "user_turn"       # set from trainer.hint_injection


@dataclass
class TruncationConfig:
    kind: str = "quote_bounded"             # quote_bounded|full
    split_mode: str = "sentence"            # sentence|delimiter (unit for snapping)
    delimiter: str = "\n\n"                 # used when split_mode == "delimiter"
    # correction cap = clamp(quote_tok_len * quote_len_factor, min_tokens, max_tokens)
    quote_len_factor: float = 1.0           # settable from trainer.rewrite_quote_len_factor
    max_tokens: int = 512                   # overridden by data.max_response_length
    min_tokens: int = 16                    # min correction length


@dataclass
class PipelineConfig:
    attributor: AttributorConfig = field(default_factory=AttributorConfig)
    rewrite: RewriteConfig = field(default_factory=RewriteConfig)
    truncation: TruncationConfig = field(default_factory=TruncationConfig)
