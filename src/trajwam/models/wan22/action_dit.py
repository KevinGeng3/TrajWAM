import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional

from trajwam.utils.logging_config import get_logger

from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import (
    DiTBlock,
    sinusoidal_embedding_1d,
    precompute_freqs_cis,
)

logger = get_logger(__name__)


class LoRALinear(nn.Module):
    """Linear layer with a trainable low-rank residual branch."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"`linear` must be nn.Linear, got {type(linear)}")
        if rank <= 0:
            raise ValueError(f"`rank` must be positive, got {rank}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"`dropout` must be in [0, 1), got {dropout}")

        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        # Keep the original parameter names so existing ActionDiT checkpoints
        # can still load into LoRA-wrapped modules with strict=False.
        self.weight = linear.weight
        self.bias = linear.bias
        self.lora_A = nn.Parameter(
            torch.empty(
                self.rank,
                self.in_features,
                device=self.weight.device,
                dtype=self.weight.dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.empty(
                self.out_features,
                self.rank,
                device=self.weight.device,
                dtype=self.weight.dtype,
            )
        )
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base + lora * self.scaling


def _module_by_name(root: nn.Module, module_name: str) -> nn.Module:
    module = root
    if not module_name:
        return module
    for part in module_name.split("."):
        module = getattr(module, part)
    return module


def _set_module_by_name(root: nn.Module, module_name: str, value: nn.Module) -> None:
    parent_name, child_name = module_name.rsplit(".", 1)
    parent = _module_by_name(root, parent_name)
    setattr(parent, child_name, value)


def _parent_child_module_names(module_name: str) -> tuple[str, str]:
    if "." not in module_name:
        return "", module_name
    return module_name.rsplit(".", 1)


class ActionHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(hidden_dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, hidden_dim) / hidden_dim**0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation.to(dtype=t.dtype, device=t.device) + t.unsqueeze(1)).chunk(2, dim=1)
        shift = shift.squeeze(1)
        scale = scale.squeeze(1)
        return self.proj(self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class ActionDiT(nn.Module):
    ACTION_BACKBONE_SKIP_PREFIXES = ("action_encoder.", "head.")
    ACTION_BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "text_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim

        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}")

        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.action_lora_config: Optional[dict[str, Any]] = None
        self.action_lora_target_modules: tuple[str, ...] = ()

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {
            key
            for key in keys
            if not any(key.startswith(prefix) for prefix in cls.ACTION_BACKBONE_SKIP_PREFIXES)
        }

    @classmethod
    def from_pretrained(
        cls,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionDiT":
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for ActionDiT.from_pretrained().")
        if skip_dit_load_from_pretrain:
            logger.info(
                "Skipping ActionDiT pretrained load (`skip_dit_load_from_pretrain=True`); "
                "initializing action expert randomly and expecting checkpoint override."
            )
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        if not action_dit_pretrained_path:
            logger.info("No `action_dit_pretrained_path` provided, initializing ActionDiT with random weights.")
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        from pathlib import Path
        p = Path(action_dit_pretrained_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[4] / p
        action_dit_pretrained_path = str(p)
        if not os.path.isfile(action_dit_pretrained_path):
            raise FileNotFoundError(
                f"`action_dit_pretrained_path` does not exist: {action_dit_pretrained_path}"
            )

        action_cfg = dict(action_dit_config)
        action_expert = cls(**action_cfg).to(device=device, dtype=torch_dtype)
        action_state = action_expert.state_dict()
        expected_backbone_keys = cls.backbone_key_set(action_state.keys())

        payload = torch.load(action_dit_pretrained_path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid action backbone payload type from {action_dit_pretrained_path}: {type(payload)}"
            )
        
        policy = payload.get("policy", {})
        if policy:
            logger.info(f"ActionDiT backbone payload policy: {policy}")

        meta = payload.get("meta")
        expected_meta = {
            "hidden_dim": int(action_cfg["hidden_dim"]),
            "ffn_dim": int(action_cfg["ffn_dim"]),
            "num_layers": int(action_cfg["num_layers"]),
            "num_heads": int(action_cfg["num_heads"]),
            "attn_head_dim": int(action_cfg["attn_head_dim"]),
            "text_dim": int(action_cfg["text_dim"]),
            "freq_dim": int(action_cfg["freq_dim"]),
            "eps": float(action_cfg["eps"]),
        }
        for key in cls.ACTION_BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {action_dit_pretrained_path}")
            expected_value = expected_meta[key]
            got_value = meta[key]
            if key == "eps":
                if abs(float(got_value) - float(expected_value)) > 1e-12:
                    raise ValueError(
                        f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                        f"expected {expected_value}, got {got_value}"
                    )
            elif int(got_value) != int(expected_value):
                raise ValueError(
                    f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                    f"expected {expected_value}, got {got_value}"
                )

        backbone_state_dict = payload.get("backbone_state_dict")
        if not isinstance(backbone_state_dict, dict):
            raise ValueError(
                f"`backbone_state_dict` must be a dict in {action_dit_pretrained_path}, "
                f"got {type(backbone_state_dict)}"
            )

        provided_keys = set(backbone_state_dict.keys())
        missing_keys = sorted(expected_backbone_keys - provided_keys)
        unexpected_keys = sorted(provided_keys - expected_backbone_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "Action backbone key mismatch in preprocessed payload. "
                f"missing={missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}, "
                f"unexpected={unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}"
            )

        merged_state = dict(action_state)
        for key in expected_backbone_keys:
            value = backbone_state_dict[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"`backbone_state_dict[{key}]` must be torch.Tensor in {action_dit_pretrained_path}, "
                    f"got {type(value)}"
                )
            target = merged_state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for `{key}` in {action_dit_pretrained_path}: "
                    f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            merged_state[key] = value.to(device=target.device, dtype=target.dtype)

        action_expert.load_state_dict(merged_state, strict=True)
        logger.info(
            "Loaded ActionDiT backbone from %s (keys=%d; random_kept_prefixes=%s).",
            action_dit_pretrained_path,
            len(expected_backbone_keys),
            list(cls.ACTION_BACKBONE_SKIP_PREFIXES),
        )
        return action_expert.to(device=device, dtype=torch_dtype)

    @staticmethod
    def normalize_lora_config(config: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if config is None:
            return None
        config = dict(config)
        enabled = bool(config.get("enabled", True))
        if not enabled:
            return None
        rank = int(config.get("rank", config.get("r", 16)))
        alpha = float(config.get("alpha", rank))
        dropout = float(config.get("dropout", 0.0))
        target_modules = config.get(
            "target_modules",
            ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o"],
        )
        if isinstance(target_modules, str):
            target_modules = [target_modules]
        target_modules = tuple(str(name) for name in target_modules)
        if rank <= 0:
            raise ValueError(f"`action_lora_config.rank` must be positive, got {rank}")
        if not target_modules:
            raise ValueError("`action_lora_config.target_modules` must not be empty.")
        return {
            "enabled": True,
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "target_modules": list(target_modules),
        }

    def apply_lora(self, config: Optional[dict[str, Any]]) -> list[str]:
        normalized = self.normalize_lora_config(config)
        if normalized is None:
            self.action_lora_config = None
            self.action_lora_target_modules = ()
            return []

        rank = int(normalized["rank"])
        alpha = float(normalized["alpha"])
        dropout = float(normalized["dropout"])
        target_modules = tuple(str(name) for name in normalized["target_modules"])

        replacements: list[tuple[str, nn.Linear]] = []
        for module_name, module in self.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if isinstance(module, LoRALinear):
                continue
            if any(module_name.endswith(target) for target in target_modules):
                replacements.append((module_name, module))

        if not replacements:
            raise ValueError(
                "No ActionDiT Linear modules matched LoRA targets: "
                f"{list(target_modules)}"
            )

        replaced_names = []
        for module_name, linear in replacements:
            _set_module_by_name(
                self,
                module_name,
                LoRALinear(
                    linear,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                ),
            )
            replaced_names.append(module_name)

        self.action_lora_config = normalized
        self.action_lora_target_modules = tuple(replaced_names)
        logger.info(
            "Applied ActionDiT LoRA: rank=%d alpha=%s dropout=%s modules=%d targets=%s",
            rank,
            alpha,
            dropout,
            len(replaced_names),
            list(target_modules),
        )
        return replaced_names

    def has_lora(self) -> bool:
        return any(isinstance(module, LoRALinear) for module in self.modules())

    def lora_parameters(self):
        for module in self.modules():
            if isinstance(module, LoRALinear):
                yield module.lora_A
                yield module.lora_B

    def set_lora_trainable(self, trainable: bool = True) -> None:
        for param in self.parameters():
            param.requires_grad_(False)
        for param in self.lora_parameters():
            param.requires_grad_(bool(trainable))

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value
            for key, value in self.state_dict().items()
            if ".lora_A" in key or ".lora_B" in key
        }

    def load_lora_state_dict(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True):
        if not isinstance(state_dict, dict):
            raise TypeError(f"`state_dict` must be a dict, got {type(state_dict)}")
        expected = self.lora_state_dict()
        if strict:
            missing = sorted(set(expected) - set(state_dict))
            unexpected = sorted(set(state_dict) - set(expected))
            if missing or unexpected:
                raise RuntimeError(
                    "ActionDiT LoRA state mismatch: "
                    f"missing={missing[:10]}{'...' if len(missing) > 10 else ''}, "
                    f"unexpected={unexpected[:10]}{'...' if len(unexpected) > 10 else ''}"
                )

        current = self.state_dict()
        with torch.no_grad():
            for key, value in state_dict.items():
                if key not in expected:
                    if strict:
                        raise RuntimeError(f"Unexpected ActionDiT LoRA key: {key}")
                    continue
                target = current[key]
                if tuple(value.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"Shape mismatch for ActionDiT LoRA key `{key}`: "
                        f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))

    def merge_lora(self) -> list[str]:
        """Merge ActionDiT LoRA residuals into base Linear weights and remove wrappers."""
        merged_names: list[str] = []
        replacements: list[tuple[str, LoRALinear]] = [
            (module_name, module)
            for module_name, module in self.named_modules()
            if isinstance(module, LoRALinear)
        ]
        if not replacements:
            self.action_lora_config = None
            self.action_lora_target_modules = ()
            return []

        for module_name, lora_module in replacements:
            merged = nn.Linear(
                lora_module.in_features,
                lora_module.out_features,
                bias=lora_module.bias is not None,
                device=lora_module.weight.device,
                dtype=lora_module.weight.dtype,
            )
            with torch.no_grad():
                merged.weight.copy_(lora_module.weight)
                delta = torch.matmul(
                    lora_module.lora_B.to(device=lora_module.weight.device, dtype=lora_module.weight.dtype),
                    lora_module.lora_A.to(device=lora_module.weight.device, dtype=lora_module.weight.dtype),
                )
                merged.weight.add_(delta, alpha=float(lora_module.scaling))
                if lora_module.bias is not None:
                    merged.bias.copy_(lora_module.bias)

            parent_name, child_name = _parent_child_module_names(module_name)
            parent = _module_by_name(self, parent_name)
            setattr(parent, child_name, merged)
            merged_names.append(module_name)

        self.action_lora_config = None
        self.action_lora_target_modules = ()
        logger.info("Merged ActionDiT LoRA into full weights: modules=%d", len(merged_names))
        return merged_names

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if action_tokens.ndim != 3:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, action_dim], got shape {tuple(action_tokens.shape)}"
            )
        if action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[2]}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(
                f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}"
            )

        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between action tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("During training, action timestep length must match batch_size.")
            timestep = timestep.expand(batch_size)

        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}")
            if context_mask.shape[0] != batch_size or context_mask.shape[1] != context.shape[1]:
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )

        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )

        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))

        tokens = self.action_encoder(action_tokens)
        context_emb = self.text_embedding(context)
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "seq_len": seq_len,
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        return self.head(tokens)

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            action_tokens=action_tokens,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        x = pre_state["tokens"]
        context = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_mask = pre_state["context_mask"]

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x,
                    context,
                    t_mod,
                    freqs,
                    context_mask=context_mask,
                )
            else:
                x = block(x, context, t_mod, freqs, context_mask=context_mask)

        return self.post_dit(x, pre_state)
