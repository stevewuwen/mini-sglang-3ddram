from __future__ import annotations

import functools
import json
import os
from typing import TYPE_CHECKING, Any, Dict, List

from huggingface_hub import hf_hub_download, snapshot_download
from tqdm.asyncio import tqdm

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


class _LocalHFConfig:
    """Lightweight config.json wrapper used when `transformers` is not installed."""

    def __init__(self, **kwargs: Any) -> None:
        self._data: Dict[str, Any] = dict(kwargs)
        for k, v in kwargs.items():
            if isinstance(v, dict) and k == "text_config":
                setattr(self, k, _LocalHFConfig(**v))
            else:
                setattr(self, k, v)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self._data.items():
            out[k] = v.to_dict() if isinstance(v, _LocalHFConfig) else v
        return out


class _LocalHFTokenizer:
    """Lightweight `tokenizers.Tokenizer` wrapper used when `transformers` is not installed."""

    def __init__(self, model_path: str) -> None:
        from tokenizers import Tokenizer

        tok_json = os.path.join(model_path, "tokenizer.json")
        if not os.path.isfile(tok_json):
            raise FileNotFoundError(
                f"Neither `transformers` is installed nor `{tok_json}` exists in {model_path!r}"
            )
        self._tokenizer = Tokenizer.from_file(tok_json)

        cfg_path = os.path.join(model_path, "tokenizer_config.json")
        tok_cfg: Dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                tok_cfg = json.load(f)

        model_cfg_path = os.path.join(model_path, "config.json")
        model_cfg: Dict[str, Any] = {}
        if os.path.isfile(model_cfg_path):
            with open(model_cfg_path, "r", encoding="utf-8") as f:
                model_cfg = json.load(f)

        self.chat_template: str | None = tok_cfg.get("chat_template")
        self.eos_token: str | None = self._extract_token_str(tok_cfg.get("eos_token"))
        self.bos_token: str | None = self._extract_token_str(tok_cfg.get("bos_token"))
        self.pad_token: str | None = self._extract_token_str(tok_cfg.get("pad_token"))

        self.eos_token_id: int | None = self._resolve_token_id(
            tok_cfg.get("eos_token_id", model_cfg.get("eos_token_id")), self.eos_token
        )
        self.bos_token_id: int | None = self._resolve_token_id(
            tok_cfg.get("bos_token_id", model_cfg.get("bos_token_id")), self.bos_token
        )
        self.pad_token_id: int | None = self._resolve_token_id(
            tok_cfg.get("pad_token_id", model_cfg.get("pad_token_id")), self.pad_token
        )

    @staticmethod
    def _extract_token_str(val: Any) -> str | None:
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            content = val.get("content")
            return content if isinstance(content, str) else None
        return None

    def _resolve_token_id(self, explicit_id: Any, token_str: str | None) -> int | None:
        if isinstance(explicit_id, int):
            return explicit_id
        if isinstance(explicit_id, list) and explicit_id and isinstance(explicit_id[0], int):
            return explicit_id[0]
        if token_str is not None:
            return self._tokenizer.token_to_id(token_str)
        return None

    def encode(self, text: str, return_tensors: str | None = None) -> Any:
        ids = self._tokenizer.encode(text).ids
        if return_tensors == "pt":
            import torch

            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, token_ids: Any, skip_special_tokens: bool = False) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def batch_decode(self, sequences: List[Any], skip_special_tokens: bool = False) -> List[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    def apply_chat_template(
        self,
        conversation: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> Any:
        if self.chat_template:
            try:
                from jinja2 import Template

                rendered = Template(self.chat_template).render(
                    messages=conversation,
                    add_generation_prompt=add_generation_prompt,
                    bos_token=self.bos_token or "",
                    eos_token=self.eos_token or "",
                )
            except Exception:
                rendered = None
        else:
            rendered = None

        if rendered is None:
            parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in conversation]
            if add_generation_prompt:
                parts.append("assistant:")
            rendered = "\n".join(parts)

        return self.encode(rendered) if tokenize else rendered


def load_tokenizer(model_path: str) -> PreTrainedTokenizerBase:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except ImportError:
        if not os.path.isdir(model_path):
            raise
        tokenizer = _LocalHFTokenizer(model_path)  # type: ignore[assignment]

    # Some Mistral models store chat_template in a separate JSON file
    if not getattr(tokenizer, "chat_template", None):
        local_ct = os.path.join(model_path, "chat_template.json")
        if os.path.isfile(local_ct):
            try:
                with open(local_ct, "r", encoding="utf-8") as f:
                    tokenizer.chat_template = json.load(f)["chat_template"]
            except Exception:
                pass
        else:
            try:
                path = hf_hub_download(repo_id=model_path, filename="chat_template.json")
                with open(path, "r", encoding="utf-8") as f:
                    tokenizer.chat_template = json.load(f)["chat_template"]
            except Exception:
                pass
    return tokenizer


@functools.cache
def _load_hf_config(model_path: str) -> Any:
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(model_path)
    except ImportError:
        cfg_path = os.path.join(model_path, "config.json")
        if not os.path.isfile(cfg_path):
            raise
        with open(cfg_path, "r", encoding="utf-8") as f:
            return _LocalHFConfig(**json.load(f))


def cached_load_hf_config(model_path: str) -> PretrainedConfig:
    config = _load_hf_config(model_path)
    return type(config)(**config.to_dict())


def download_hf_weight(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    try:
        return snapshot_download(
            model_path,
            allow_patterns=["*.safetensors"],
            tqdm_class=DisabledTqdm,
        )
    except Exception as e:
        raise ValueError(
            f"Model path '{model_path}' is neither a local directory nor a valid model ID: {e}"
        )
