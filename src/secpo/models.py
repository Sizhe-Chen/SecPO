"""Model identities shared by training, serving and evaluation.

Revisions are pinned to the source checkpoints used by this repository.
A profile describes the base architecture. The evaluated adapter or checkpoint
and the trust policy are separate choices.
"""
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    revision: str
    model_type: str
    tokenizer_subfolder: str | None = None

    @property
    def family(self) -> str:
        return "llama" if self.model_type == "llama" else "qwen"

    @property
    def multimodal(self) -> bool:
        return self.model_type in {"qwen3_5", "qwen4_moe"}

    @property
    def thinking(self) -> bool:
        return self.model_type in {"qwen3_5", "qwen4_moe"}


MODELS = {
    spec.key: spec for spec in (
        ModelSpec("qwen3_4b", "Qwen/Qwen3-4B-Instruct-2507",
                  "cdbee75f17c01a7cc42f958dc650907174af0554", "qwen3"),
        ModelSpec("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct",
                  "0e9e39f249a16976918f6564b8830bc894c89659", "llama"),
        ModelSpec("qwen36_27b", "Qwen/Qwen3.6-27B",
                  "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9", "qwen3_5"),
        ModelSpec("qwen38_27b", "Qwen/Qwen3.8-27B",
                  "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", "qwen3_5"),
        ModelSpec("qwen4_35b_a3b", "Qwen/Qwen4-35B-A3B",
                  "c93e56b88723044caa5fb44d752795e41f7a0cc8", "qwen4_moe", "tokenizer-compat"),
    )
}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]", "", name.strip().lower())


_ALIASES = {
    _normalize(name): spec for spec in MODELS.values()
    for name in (spec.key, spec.model_id, spec.model_id.split("/")[-1])
}


def resolve_model(name_or_id: str) -> ModelSpec:
    """Accept a profile key, exact Hub ID, or model basename. Never guess from a substring."""
    try:
        return _ALIASES[_normalize(name_or_id)]
    except KeyError:
        raise ValueError(f"Unknown model {name_or_id!r}. Available profiles: {', '.join(MODELS)}") from None


def compatibility_tokenizer_dir(spec: ModelSpec, revision: str | None) -> Path:
    """Resolve only the three compatibility assets, including from an offline Hub cache."""
    from huggingface_hub import hf_hub_download

    directory = spec.tokenizer_subfolder
    if not directory:
        raise ValueError(f"{spec.model_id} does not use a separate tokenizer")
    paths = [Path(hf_hub_download(spec.model_id, f"{directory}/{file}", revision=revision or spec.revision))
             for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    if len({path.parent for path in paths}) != 1:
        raise ValueError("Tokenizer files resolved to different revisions")
    return paths[0].parent


def load_hf_tokenizer(loader, name, *, revision, subfolder="", **options):
    """Avoid AutoTokenizer probing for a nonexistent nested config.json on the Hub."""
    spec = MODELS["qwen4_35b_a3b"]
    if not subfolder and Path(name, spec.tokenizer_subfolder).is_dir():
        subfolder = spec.tokenizer_subfolder  # A local copy of Qwen4. Its other tokenizer splits Thai and Hindi differently.
    if name == spec.model_id and subfolder == spec.tokenizer_subfolder:
        folder = compatibility_tokenizer_dir(spec, revision)
        return loader.from_pretrained(folder, local_files_only=True, **options)
    return loader.from_pretrained(name, revision=revision, subfolder=subfolder or "", **options)
