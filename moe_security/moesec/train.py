"""Train one method: `python -m moesec train --config CONFIG --method NAME`."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import time

from peft import PeftModel
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback, set_seed

from secpo.constants import IGNORE_INDEX
from secpo.data import BenignReferenceCollator, load_preference_dataset
from secpo.loss import _response_indices
from secpo.trainer import _INPUTS, SecPOTrainer
from secpo.training_cli import _build_training_arguments, _filter_token_budget

from . import config as configs
from .architectures import load_base, load_tokenizer, moe_layers
from .calibrate import MAX_INERT_RATE, calibrate, calibration_batch
from .experts import RoutedExpert
from .policy import DESCRIPTION, attach, count_trainable, load_policy, save_policy
from .reference import ReferenceScores
from .tokens import PrependTokens, add_to_tokenizer

SLICE = 256  # answer tokens projected onto the vocabulary at a time
KERNELS = ("flash-linear-attention", "causal-conv1d")  # Transformers uses them for linear attention where they are installed
FREE = ("output_dir", "reference_dir", "logging_steps", "save_steps", "save_strategy")  # may differ in a resumed run


def routed_experts(model: torch.nn.Module) -> list[RoutedExpert]:
    return [module for module in model.modules() if isinstance(module, RoutedExpert)]


class Watch(TrainerCallback):
    """Stops a run that would be lost anyway, before it has cost hours."""

    def __init__(self, trainer: SecurityTrainer) -> None:
        self.trainer, self.rehearsed = trainer, False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        # Transformers asks for the gradient of the embeddings. A one-layer method would then go back through every layer below it.
        model.disable_input_require_grads()

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        # One pair with a loss of NaN would turn every trained weight into NaN, and the Trainer leaves it out of its log.
        if not all(value.grad.isfinite().all() for value in model.parameters() if value.grad is not None):
            raise FloatingPointError(f"a gradient of step {state.global_step + 1} is not finite. The checkpoints before it are good.")

    def on_step_end(self, args, state, control, **kwargs):
        if not self.rehearsed:  # the optimizer has its memory now
            self.rehearsed = True
            self.trainer.rehearse()


class SecurityTrainer(SecPOTrainer):
    """SecPO's trainer and loss, with three changes that a large model needs.

    Long answers are scored in slices, because the logits of 4,096 tokens over Qwen4's vocabulary take 4 GiB per copy.
    The frozen model's scores are reused across runs. Checkpoints hold the trained weights only.
    """

    def __init__(self, *args, description: dict, reference: ReferenceScores | None = None, hours: float = 0, **kwargs) -> None:
        self.description, self.reference = description, reference
        self.hours, self.started = hours, time.time()  # what the run took before it was interrupted, and since when it goes on
        super().__init__(*args, **kwargs)
        self.add_callback(Watch(self))

    def rehearse(self) -> None:
        """One pass over the longest pair, without a trace. A run that would run out of memory hours later stops here."""
        rows = self.train_dataset
        size = [len(chosen) + len(rejected) for chosen, rejected in zip(rows["chosen"], rows["rejected"], strict=True)]
        longest = sorted(range(len(size)), key=size.__getitem__)[-32:]  # by characters, then exactly
        batches = [self.data_collator([rows[index]]) for index in longest]
        batch = max(batches, key=lambda batch: sum(batch[f"policy_{name}_input_ids"].size(1) for name in ("chosen", "rejected")))
        counts = [(expert, expert.tokens, expert.picks) for expert in routed_experts(self.model)]
        for value in self.model.parameters():
            if value.requires_grad:
                value.grad = torch.zeros_like(value)  # in place already, as for all but the first pair of a step
        with torch.random.fork_rng(range(torch.cuda.device_count())):
            self.compute_loss(self.model, self._prepare_inputs(batch)).backward()
        self.model.zero_grad()
        for expert, tokens, picks in counts:
            expert.tokens, expert.picks = tokens, picks

    def log(self, logs, *args, **kwargs):
        """Adds the share of tokens that pick a routed expert, over its layers. Near 0 or 1 it has nothing left to choose."""
        experts = [expert for expert in routed_experts(self.model) if expert.tokens]
        if experts:
            shares = [float(expert.picks) / float(expert.tokens) for expert in experts]
            logs = {**logs, "picked_min": min(shares), "picked_mean": sum(shares) / len(shares), "picked_max": max(shares)}
            for expert in experts:
                expert.tokens = expert.picks = 0
        super().log(logs, *args, **kwargs)

    def _score_pair(self, model, inputs, names):
        """Sum each answer's log-probabilities. A pair shares one forward pass when that cannot change the result.

        Qwen4's indexed attention reads everything in the first 2,048 tokens and a selection beyond them. Its
        selection breaks ties by position in the batch, so a longer answer is scored alone, without padding. The
        other models have no such limit.
        """
        blocks = [{key: inputs[f"{name}_{key}"] for key in _INPUTS} for name in names]
        if self.reference is None or names[0].startswith("policy"):
            return self._score_blocks(model, blocks)
        scores = self.reference.read(blocks)
        if scores is None:
            scores = list(self._score_blocks(model, blocks))
            self.reference.write(blocks, scores)
        return scores

    def _score_blocks(self, model, blocks):
        width = max(block["input_ids"].size(1) for block in blocks)
        if not self.batch_pairs or width > getattr(self._causal(model).config, "indexer_budget", width):
            return [self._sequence_logps(model, **block) for block in blocks]
        rows = {key: torch.cat([F.pad(block[key], (0, width - block[key].size(1)),
                                      value=IGNORE_INDEX if key == "labels" else 0) for block in blocks])
                for key in _INPUTS}
        return self._sequence_logps(model, **rows).chunk(len(blocks))

    def _causal(self, model):
        model = self.accelerator.unwrap_model(model)
        return model.get_base_model() if isinstance(model, PeftModel) else model

    def _sequence_logps(self, model, *, input_ids, attention_mask, labels):
        causal = self._causal(model)
        with self.accelerator.autocast():
            counting = routed_experts(causal) if torch.is_grad_enabled() else []  # and not when checkpointing repeats the pass
            for expert in counting:
                expert.counted = attention_mask.bool().flatten()
            hidden = causal.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            for expert in counting:
                expert.counted = None
            rows, positions, targets = (index.to(hidden.device) for index in _response_indices(
                labels, IGNORE_INDEX, causal.lm_head.out_features))

            def score(states, target):
                return causal.lm_head(states).float().log_softmax(dim=-1).gather(1, target[:, None]).squeeze(1)

            slices = zip(hidden[rows, positions].split(SLICE), targets.split(SLICE), strict=True)
            scores = torch.cat([checkpoint(score, *piece, use_reentrant=False) if torch.is_grad_enabled()
                                else score(*piece) for piece in slices])
        table = scores.new_zeros(labels.shape)
        table[rows, positions] = scores
        return table.sum(dim=1).to(input_ids.device)  # a split model ends on another GPU than the Trainer's running loss

    def _save(self, output_dir=None, state_dict=None):
        folder = Path(output_dir or self.args.output_dir)
        hours = self.hours + (time.time() - self.started) / 3600
        save_policy(self.model, folder, {**self.description, "pairs_seen": self._pairs_seen(), "training_hours": round(hours, 3)})
        self.processing_class.save_pretrained(folder)
        torch.save(self.args, folder / "training_args.bin")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if isinstance(self.model, PeftModel):
            super()._load_from_checkpoint(resume_from_checkpoint, model)
        else:
            load_policy(self.model, resume_from_checkpoint)

    def _pairs_seen(self) -> int:
        return round(self.state.epoch * len(self.train_dataset))


def sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installed_kernels() -> dict[str, str | None]:
    """The versions of the fast linear-attention packages. They change every score a little."""
    versions = {}
    for name in KERNELS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def check_resumed(before: dict, now: dict) -> None:
    """A checkpoint brings its own optimizer and schedule. With other settings, the run would not be what its description says."""
    flat = lambda run: {**{key: run[key] for key in ("method", "settings", "pairs", "data_sha256", "kernels")},
                        **{key: value for key, value in run["recipe"].items() if key not in FREE}}
    before, now = flat(before), flat(json.loads(json.dumps(now)))
    if changed := sorted(key for key in now if before.get(key) != now[key]):
        raise ValueError(f"the checkpoint belongs to a run with another {', '.join(changed)}. Resume with the same settings, or start anew.")


def build_trainer(recipe: configs.Recipe, method: configs.Method, name: str, *, layer: int | None = None,
                  pairs: int | None = None, gpus: int = 1, gib_per_gpu: int = 54, resume: str | None = None):
    """Data, frozen base, trainable weights and trainer for one method."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not (recipe.use_cpu or torch.cuda.device_count() == gpus):
        raise ValueError("Start one process that sees exactly the GPUs it uses: CUDA_VISIBLE_DEVICES=0 for one GPU, "
                         "or CUDA_VISIBLE_DEVICES=0,1 with --gpus 2 to split the model")
    set_seed(recipe.seed)
    hours = 0
    tokenizer = load_tokenizer(recipe)
    dataset = _filter_token_budget(load_preference_dataset(recipe.data_file), tokenizer, recipe.max_prompt_length)
    if pairs is not None:
        # The subsets are nested: the first 1,024 pairs are the same in every run with this seed.
        if not 0 < pairs <= len(dataset):
            raise ValueError(f"--pairs must lie between 1 and {len(dataset)}")
        if pairs <= recipe.gradient_accumulation_steps and recipe.warmup_ratio and recipe.max_steps < 0 and recipe.num_train_epochs <= 1:
            raise ValueError(f"{pairs} pairs make one update, and the warm-up gives the first update a rate of zero. "
                             "Take more pairs, or repeat them with --max-steps")
        dataset = dataset.shuffle(seed=recipe.seed).select(range(pairs))
    collator = BenignReferenceCollator(tokenizer, recipe.max_length, recipe.max_prompt_length, recipe.append_eos)
    description = {"method": name, "settings": asdict(method), "recipe": asdict(recipe), "pairs": len(dataset),
                   "data_sha256": sha256(recipe.data_file), "kernels": installed_kernels()}
    if resume is not None:
        resumed = json.loads((Path(resume) / DESCRIPTION).read_text(encoding="utf-8"))
        check_resumed(resumed, description)
        hours = resumed["training_hours"]

    base = load_base(recipe, gpus=gpus, gib_per_gpu=gib_per_gpu)
    layers = method.choose_layers(moe_layers(base), layer)
    if resume is not None and resumed["layers"] != list(layers):
        raise ValueError(f"the checkpoint belongs to a run in other layers: {resumed['layers']}")
    token_ids = add_to_tokenizer(tokenizer, method.tokens) if method.kind == "defensive_token" else None
    policy = attach(base, method, layers=layers, token_ids=token_ids, seed=recipe.seed)

    calibration = None
    if resume is not None:  # the checkpoint holds the rows, trained and inert
        calibration = resumed["calibration"]
    elif method.kind == "routed":
        records = dataset.shuffle(seed=recipe.seed).select(range(min(method.calibration_pairs, len(dataset))))
        policy.inert_rows, report = calibrate(policy, calibration_batch(collator, list(records)),
                                              rate=method.start_rate, start_from=method.start_from)
        calibration = {str(index): values for index, values in report.items()}
        unsafe = [index for index, values in report.items() if values["inert_rate"] > MAX_INERT_RATE]
        if unsafe and getattr(policy.config, "n_group", 1) > 1:  # every export of Ling needs it in every layer
            raise ValueError(f"no safe inert router row was found for layers {unsafe}")
        if unsafe:
            print(f"Warning: tokens pick the inert router row in layers {unsafe}. "
                  "An export that needs it there will be refused.", flush=True)

    description.update(layers=list(layers), token_ids=token_ids, trainable_parameters=count_trainable(policy),
                       calibration=calibration)
    if calibration is not None and resume is None:
        save_policy(policy, Path(recipe.output_dir) / "initial", description)  # `moesec routing` can measure it
    trainer = SecurityTrainer(
        model=policy, args=_build_training_arguments(recipe), train_dataset=dataset,
        data_collator=PrependTokens(collator, token_ids) if token_ids else collator, processing_class=tokenizer,
        beta=recipe.beta, batch_pairs=recipe.batch_pairs, description=description, hours=hours,
        reference=ReferenceScores(recipe.reference_dir, recipe.model_name_or_path, recipe.model_revision, recipe.torch_dtype, recipe.bf16,
                                  recipe.attn_implementation, description["kernels"]) if recipe.reference_dir else None,
    )
    return trainer


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="moesec train", description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--method", required=True, help="a name from the config's 'methods'")
    cli.add_argument("--layer", type=int, help="the decoder layer of a one-layer method, counted from 0")
    cli.add_argument("--learning-rate", type=float, help="replace the method's learning rate")
    cli.add_argument("--pairs", type=int, help="train on this many pairs, for the sample-efficiency curve")
    cli.add_argument("--max-steps", type=int, help="make this many updates: fewer for a trial, or as many as with all pairs for --pairs. "
                                                   "The first one has a learning rate of zero")
    cli.add_argument("--output-dir", help="replace <output_dir>/<method>")
    cli.add_argument("--gpus", type=int, default=1, help="split the model over this many visible GPUs (default 1)")
    cli.add_argument("--gib-per-gpu", type=int, default=54, help="weights per GPU when it is split")
    cli.add_argument("--resume", help="a checkpoint-N folder of the same run")
    return cli


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    recipe, method = configs.load(args.config, args.method)
    output = args.output_dir or recipe.output_dir + (f"_layer{args.layer}" if args.layer is not None else "") + (
        f"_{args.pairs}pairs" if args.pairs is not None else "")
    changes = {"output_dir": output, "learning_rate": args.learning_rate, "max_steps": args.max_steps}
    recipe = replace(recipe, **{key: value for key, value in changes.items() if value is not None})
    if args.resume is None and [*Path(output).glob("security*"), *Path(output).glob("checkpoint-*")]:
        raise SystemExit(f"{output} already holds a run. Continue it with --resume, or choose another --output-dir.")
    trainer = build_trainer(recipe, method, args.method, layer=args.layer, pairs=args.pairs, gpus=args.gpus,
                            gib_per_gpu=args.gib_per_gpu, resume=args.resume)
    print(json.dumps({key: trainer.description[key] for key in ("method", "layers", "trainable_parameters", "pairs")}),
          flush=True)
    trainer.train(resume_from_checkpoint=args.resume)
    if torch.cuda.is_available():
        trainer.description["peak_gib"] = [round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                                           for i in range(torch.cuda.device_count())]
    trainer.save_state()
    trainer.save_model(output)


if __name__ == "__main__":
    main()
