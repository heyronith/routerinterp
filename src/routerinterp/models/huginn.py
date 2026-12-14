"""Huginn-500B native inference adapter.

Uses the pinned xLLM native loader. Transformers AutoModel is not a substitute.
Heavyweight imports are deferred so CPU CI remains import-safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from routerinterp.models.checkpoint import verify_local_checkpoint
from routerinterp.models.manifest import ManifestError
from routerinterp.models.pins import HuginnPins, load_huginn_pins


class NativeLoaderUnavailable(RuntimeError):
    """xLLM / CUDA stack is not available in this environment."""


class TokenizerProtocol(Protocol):
    def encode(
        self, text: str, *, bos: bool = True, eos: bool = False
    ) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


@dataclass
class LoadedHuginn:
    model: Any
    tokenizer: Any
    model_config: Any
    pins: HuginnPins
    artifact_dir: Path
    device: str


def require_xllm() -> None:
    try:
        import xllm  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised via mock in tests
        raise NativeLoaderUnavailable(
            "xLLM is not installed. Install the pinned xllm-loop commit in the "
            "Modal / GPU environment (see configs/xllm_dependencies.toml)."
        ) from exc


def import_native_loader() -> Any:
    require_xllm()
    try:
        from xllm.paper_part1.native_inference import (  # type: ignore[import-not-found]
            load_native_model,
        )
    except ImportError as exc:  # pragma: no cover
        raise NativeLoaderUnavailable(
            "xllm.paper_part1.native_inference.load_native_model is unavailable"
        ) from exc
    return load_native_model


def freeze_parameters(model: Any) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def assert_eval_mode(model: Any) -> None:
    if bool(model.training):
        raise RuntimeError("model must be in evaluation mode")


def assert_batch_size_one(batch_size: int) -> None:
    if batch_size != 1:
        raise ValueError(
            "batch size must be 1 for the T005 reference path "
            "(no state-init patches in this task)"
        )


def assert_architecture_matches(model_config: Any, pins: HuginnPins) -> None:
    checks = {
        "arch": getattr(model_config, "arch", None),
        "num_layers": getattr(model_config, "num_layers", None),
        "huginn_prelude_layers": getattr(model_config, "huginn_prelude_layers", None),
        "huginn_recurrent_layers": getattr(
            model_config, "huginn_recurrent_layers", None
        ),
        "huginn_coda_layers": getattr(model_config, "huginn_coda_layers", None),
        "loop_times": getattr(model_config, "loop_times", None),
        "model_dim": getattr(model_config, "model_dim", None),
        "num_experts": getattr(model_config, "num_experts", None),
        "num_activated_experts": getattr(model_config, "num_activated_experts", None),
        "vocab_size": getattr(model_config, "vocab_size", None),
    }
    expected = {
        "arch": pins.arch,
        "num_layers": pins.num_layers,
        "huginn_prelude_layers": pins.huginn_prelude_layers,
        "huginn_recurrent_layers": pins.huginn_recurrent_layers,
        "huginn_coda_layers": pins.huginn_coda_layers,
        "loop_times": pins.loop_times,
        "model_dim": pins.model_dim,
        "num_experts": pins.num_experts,
        "num_activated_experts": pins.num_activated_experts,
        "vocab_size": pins.vocab_size,
    }
    mismatches = {
        key: (checks[key], expected[key])
        for key in expected
        if checks[key] != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"loaded config does not match approved pins: {mismatches}")


class HuginnModelAdapter:
    """Tokenize, load, and run batch-1 native forward passes."""

    def __init__(self, pins: HuginnPins | None = None) -> None:
        self.pins = pins or load_huginn_pins()
        self._loaded: LoadedHuginn | None = None

    @property
    def loaded(self) -> LoadedHuginn:
        if self._loaded is None:
            raise RuntimeError("model is not loaded; call load() first")
        return self._loaded

    def load(
        self,
        artifact_dir: str | Path,
        *,
        device: str | None = None,
        skip_integrity: bool = False,
        loader: Any | None = None,
    ) -> LoadedHuginn:
        """Verify integrity, then native-load with the verified upstream API.

        ``skip_integrity`` is allowed only together with an injected ``loader``
        test fixture. Production and T005-B paths must leave both unset/default.
        The loader is always invoked as ``load_fn(root, device=...)`` to match
        ``xllm.paper_part1.native_inference.load_native_model``.
        """
        root = Path(artifact_dir)
        if skip_integrity and loader is None:
            raise ValueError(
                "skip_integrity is restricted to injected test fixtures; "
                "provide loader=..."
            )
        if not skip_integrity:
            verify_local_checkpoint(root, self.pins)
        load_fn = loader or import_native_loader()
        model, tokenizer, model_config = load_fn(root, device=device)
        assert_architecture_matches(model_config, self.pins)
        model.eval()
        freeze_parameters(model)
        assert_eval_mode(model)
        resolved_device = device or str(
            next(model.parameters()).device  # type: ignore[union-attr]
        )
        self._loaded = LoadedHuginn(
            model=model,
            tokenizer=tokenizer,
            model_config=model_config,
            pins=self.pins,
            artifact_dir=root,
            device=resolved_device,
        )
        return self._loaded

    def tokenize(self, text: str, *, bos: bool = True, eos: bool = False) -> list[int]:
        return list(self.loaded.tokenizer.encode(text, bos=bos, eos=eos))

    def next_token_logits(
        self,
        token_ids: list[int],
        *,
        torch_module: Any | None = None,
    ) -> Any:
        """Return next-token logits for a single sequence (batch size 1)."""
        assert_batch_size_one(1)
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        torch = torch_module
        if torch is None:
            try:
                import torch as torch_mod
            except ImportError as exc:  # pragma: no cover
                raise NativeLoaderUnavailable("torch is required") from exc
            torch = torch_mod

        model = self.loaded.model
        device = next(model.parameters()).device
        tokens = torch.tensor([token_ids], device=device, dtype=torch.long)
        assert_batch_size_one(int(tokens.shape[0]))
        with torch.inference_mode():
            outputs = model(tokens, multi_segments=False)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        if logits.ndim != 3:
            raise RuntimeError(
                f"expected logits rank 3, got shape {tuple(logits.shape)}"
            )
        vocab = int(logits.shape[-1])
        if vocab != self.pins.vocab_size and vocab != int(
            getattr(self.loaded.model_config, "vocab_size", vocab)
        ):
            raise RuntimeError(
                f"unexpected vocab dimension {vocab}; "
                f"expected {self.pins.vocab_size}"
            )
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite logits")
        return logits[:, -1, :]


def load_huginn_checkpoint(
    artifact_dir: str | Path,
    *,
    pins: HuginnPins | None = None,
    device: str | None = None,
) -> LoadedHuginn:
    """Convenience wrapper: integrity check then native load."""
    adapter = HuginnModelAdapter(pins=pins)
    return adapter.load(artifact_dir, device=device, skip_integrity=False)


__all__ = [
    "HuginnModelAdapter",
    "LoadedHuginn",
    "ManifestError",
    "NativeLoaderUnavailable",
    "assert_architecture_matches",
    "assert_batch_size_one",
    "assert_eval_mode",
    "freeze_parameters",
    "import_native_loader",
    "load_huginn_checkpoint",
    "require_xllm",
]
