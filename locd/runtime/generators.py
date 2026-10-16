"""vLLM engine wrapper.

chat() serves sampling and attribution; continue_from_ids() continues from a raw
token prefix (the local rewrite).
"""

from __future__ import annotations

from typing import List


class VLLMEngine:
    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
        tensor_parallel_size: int = 1,
        seed: int = 0,
        enforce_eager: bool = True,
    ):
        from vllm import LLM

        self.model_path = model_path
        self.llm = LLM(
            model=model_path,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            enforce_eager=enforce_eager,
            # trust_remote_code stays off (Qwen3 is natively supported).
            trust_remote_code=False,
        )

    def _sp(self, temperature, top_p, max_tokens):
        from vllm import SamplingParams

        return SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens)

    def chat(
        self,
        conversations: List[List[dict]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
    ) -> List[str]:
        outs = self.llm.chat(
            conversations,
            self._sp(temperature, top_p, max_tokens),
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": enable_thinking},
            use_tqdm=len(conversations) > 1,
        )
        return [o.outputs[0].text for o in outs]

    def continue_from_ids(
        self,
        token_ids_list: List[List[int]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 1024,
    ) -> List[str]:
        from vllm import TokensPrompt

        prompts = [TokensPrompt(prompt_token_ids=list(ids)) for ids in token_ids_list]
        outs = self.llm.generate(prompts, self._sp(temperature, top_p, max_tokens),
                                 use_tqdm=len(prompts) > 1)
        return [o.outputs[0].text for o in outs]

    # ---- adapters matching attributor.GeneratorFn / rewriter.ContinuationFn ----
    def make_chat_fn(self, temperature=0.7, top_p=0.9, max_tokens=2048, enable_thinking=False):
        def _fn(convs: List[List[dict]]) -> List[str]:
            return self.chat(convs, temperature, top_p, max_tokens, enable_thinking)
        return _fn

    def make_continuation_fn(self, temperature=0.7, top_p=0.9, max_tokens=1024):
        def _fn(ids_list: List[List[int]]) -> List[str]:
            return self.continue_from_ids(ids_list, temperature, top_p, max_tokens)
        return _fn
