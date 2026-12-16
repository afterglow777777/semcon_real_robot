"""The brain: Qwen3-VL (frozen ViT + projector, LoRA on the LLM) that turns (image, verified history) into a
SemCon v1 ContactBeatChunk. One forward pass on the fast path; a written failure analysis on the slow path.

The policy interface (`plan`) is shared with the oracle (oracle.py) so the runner cannot tell them apart.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from semcon import beat as B
from semcon.prompts import messages

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "third_party" / "models" / "Qwen3-VL-8B-Instruct"
MAX_SIDE = 1280             # the D435i colour stream (1280 x 720) reaches the model whole: small objects need the pixels


@dataclass
class PlanContext:
    instruction: str
    history: list[str]
    held_object: str | None = None
    robot: str = "single_arm"
    n_total: int = -1          # total history length before truncation (-1: history is complete)


@dataclass
class PlanOutput:
    mode: str
    raw: str
    think: str
    chunk: dict | None
    errors: list[str]
    latency_s: float
    json_span: tuple[int, int] | None = None
    raw_chunk: dict | None = None
    meta: dict[str, Any] = field(default_factory=dict)   # RL: prompt ids, generated ids


class ThinkBudget:
    """Logits processor: once a generated <think> has run `budget` tokens without closing, force the tokens that close
    it and open the JSON fence, so every slow-path answer reaches its chunk. Unbounded thinks ran out of tokens before
    any JSON on 134 of 631 closed-loop plans (cl1, median 7.8k characters, while training thinks are ~1k).
    Rows whose answer does not start a think are left alone."""

    def __init__(self, prompt_len: int, budget: int, open_ids: list[int], close_ids: list[int], force_ids: list[int]):
        self.L, self.budget = int(prompt_len), int(budget)
        self.open, self.close, self.force = list(open_ids), list(close_ids), list(force_ids)
        self.state: dict[int, object] = {}       # row -> "open" | int (next forced position) | "done"
        self.forced: set[int] = set()

    @staticmethod
    def _ends_with(row, sub: list[int]) -> bool:
        return len(sub) > 0 and row.shape[0] >= len(sub) and row[-len(sub):].tolist() == sub

    def __call__(self, input_ids, scores):
        n_gen = input_ids.shape[1] - self.L
        for b in range(input_ids.shape[0]):
            st = self.state.get(b)
            if st == "done":
                continue
            row = input_ids[b, self.L:]
            if st is None:
                if self._ends_with(row, self.open):
                    self.state[b] = st = "open"
                elif n_gen > len(self.open) + 8:          # the answer did not start with a think
                    self.state[b] = "done"
                    continue
                else:
                    continue
            if st == "open":
                if self._ends_with(row, self.close):
                    self.state[b] = "done"
                    continue
                if n_gen < self.budget:
                    continue
                st = 0
                self.forced.add(b)
            scores[b, :] = float("-inf")
            scores[b, self.force[st]] = 0.0
            self.state[b] = st + 1 if st + 1 < len(self.force) else "done"
        return scores


def prep_image(rgb_or_img) -> Image.Image:
    img = rgb_or_img if isinstance(rgb_or_img, Image.Image) else Image.fromarray(rgb_or_img)
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img = img.copy()
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


class Brain:
    def __init__(self, model, processor, *, max_new_tokens_fast: int = 1000, max_new_tokens_slow: int = 1800,
                 think_budget_tokens: int = 512):
        self.model, self.processor = model, processor
        self.max_new = {"fast": max_new_tokens_fast, "slow": max_new_tokens_slow}
        self.think_budget = int(think_budget_tokens)      # 0: unbounded

    def _think_budget(self, prompt_len: int):
        tok = self.processor.tokenizer
        enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
        return ThinkBudget(prompt_len, self.think_budget, enc("<think>"), enc("</think>"), enc("\n</think>\n```json\n"))

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL, adapters: tuple[str, ...] = (), device: str = "cuda",
             **kw) -> "Brain":
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(str(model_path))
        proc.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path), dtype=torch.bfloat16,
                                                                attn_implementation="sdpa").to(device)
        if len(adapters) > 1:
            raise ValueError("one adapter per brain: RL continues the SFT adapter, so its output is the full adapter")
        if adapters:
            from peft import PeftModel
            # kept unmerged: merging a LoRA into bf16 weights rounds away much of the update (semcon/trainlib.py)
            model = PeftModel.from_pretrained(model, str(adapters[0]))
        model.eval()
        return cls(model, proc, **kw)

    def encode(self, image: Image.Image, ctx: PlanContext, mode: str):
        msgs = messages(image, ctx.instruction, ctx.history, ctx.held_object, mode, ctx.robot)
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt")

    def generate(self, rgb, ctx: PlanContext, mode: str, *, n: int = 1, do_sample: bool = False,
                 temperature: float = 0.8, top_p: float = 0.95, seed: int | None = None) -> list[PlanOutput]:
        import torch
        image = prep_image(rgb)
        inputs = self.encode(image, ctx, mode).to(self.model.device)
        kw = dict(max_new_tokens=self.max_new[mode], do_sample=do_sample, use_cache=True, num_return_sequences=n)
        budget = None
        if self.think_budget > 0:
            from transformers import LogitsProcessorList
            budget = self._think_budget(inputs["input_ids"].shape[1])
            kw["logits_processor"] = LogitsProcessorList([budget])
        if do_sample:
            kw.update(temperature=temperature, top_p=top_p, top_k=0)
        if seed is not None:
            torch.manual_seed(seed)
        was_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **kw)
        lat = (time.perf_counter() - t0) / max(1, n)
        if was_training:
            self.model.train()
        L = inputs["input_ids"].shape[1]
        gen = out[:, L:]
        texts = self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        res = []
        for i, raw in enumerate(texts):
            r = B.parse_and_validate(raw, robot=ctx.robot, held_object=ctx.held_object)
            res.append(PlanOutput(mode=mode, raw=raw, think=r["think"], chunk=r["chunk"], errors=r["errors"],
                                  latency_s=lat, json_span=r["json_span"], raw_chunk=r.get("raw_chunk"),
                                  meta=dict(gen_ids=gen[i].detach().cpu(), image=image, ctx=ctx,
                                            think_forced=budget is not None and i in budget.forced)))
        return res

    def plan(self, rgb, ctx: PlanContext, mode: str = "fast") -> PlanOutput:
        return self.generate(rgb, ctx, mode)[0]

    def ask(self, rgb, question: str, max_new_tokens: int = 128) -> str:
        """Free-form question (E2 probes): no system prompt, greedy."""
        import torch
        image = prep_image(rgb)
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
