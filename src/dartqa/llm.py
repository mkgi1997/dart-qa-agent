"""생성 모델 래퍼. 모든 시스템(A·B·C·C-1)이 같은 chat(messages) 인터페이스를 쓴다.

- HFChatLLM: google/gemma-4-E4B-it 4bit NF4 (Colab T4). notebooks/00 과 같은 로드·디코딩 설정.
- ScriptedLLM: 테스트용 가짜 모델. 정해진 응답을 차례로 내거나, 함수로 응답을 만든다.
"""
from __future__ import annotations

import os
import time
from typing import Callable

GEN_MODEL_ID = "google/gemma-4-E4B-it"   # 고정. 예비: Gemma 4 12B (환경변수 DARTQA_MODEL_ID 로만 바꾼다)


class HFChatLLM:
    def __init__(self, model_id: str | None = None, max_new_tokens: int = 384):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_id = model_id or os.environ.get("DARTQA_MODEL_ID", GEN_MODEL_ID)
        self.max_new_tokens = max_new_tokens
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, quantization_config=bnb,
                                                          device_map="auto", dtype=torch.float16)
        self.model.eval()
        self._torch = torch
        self.last = {}

    def _prompt(self, messages):
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # system 역할을 받지 않는 템플릿이면 첫 user 메시지 앞에 붙인다
            sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            rest[0]["content"] = sys_txt + "\n\n" + rest[0]["content"]
            return self.tokenizer.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)

    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        prompt = self._prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        t0 = time.time()
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None, top_k=None)
        new = out[0, inputs["input_ids"].shape[1]:]
        self.last = {"prompt_tokens": int(inputs["input_ids"].shape[1]), "new_tokens": int(new.shape[0]),
                     "sec": round(time.time() - t0, 2)}
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()


class ScriptedLLM:
    """가짜 모델. responses 가 목록이면 차례로, 함수면 fn(messages) 결과를 돌려준다. 받은 메시지는 calls 에 남는다."""

    def __init__(self, responses: list[str] | Callable[[list[dict]], str], model_id: str = "scripted"):
        self.responses = responses
        self.model_id = model_id
        self.calls: list[list[dict]] = []
        self.last = {}

    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        self.calls.append([dict(m) for m in messages])
        if callable(self.responses):
            out = self.responses(messages)
        else:
            if not self.responses:
                raise RuntimeError("ScriptedLLM: 준비된 응답이 없습니다")
            out = self.responses.pop(0)
        self.last = {"prompt_tokens": sum(len(m["content"]) for m in messages), "new_tokens": len(out), "sec": 0.0}
        return out
