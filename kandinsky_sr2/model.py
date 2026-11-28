"""Native ComfyUI model implementation for Kandinsky-ImageSR-2.0.

Uses ComfyUI operations, comfy-kitchen fused AdaLN and in-place QK-RMSNorm+RoPE,
fused linear+residual epilogues via ``comfy.ops.linear_input_act``, optional
Triton fused residual/bias+AdaLN epilogues (with eager fallback), ComfyUI
dynamic-VBAR block prefetching, and opaque ComfyUI attention dispatch
(``ComfyAttention`` / ``optimized_attention``).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import (
    AttentionTensorContainer,
    ComfyAttention,
    optimized_attention,
)

try:
    import comfy.model_prefetch as _model_prefetch
except ImportError:
    _model_prefetch = None

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

DEFAULT_BAKED_TIMESTEPS: tuple[float, ...] = (
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
)

DEFAULT_TIMESTEPS: dict[int, float] = {2: 0.15, 4: 0.244}

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

VAE_SCALING_FACTOR: float = 0.3611
LAYERNORM_EPS: float = 1e-5
RMSNORM_EPS: float = float(torch.finfo(torch.float32).eps)


def _get_ck():
    if not getattr(comfy.quant_ops, "_CK_AVAILABLE", False):
        return None
    return getattr(comfy.quant_ops, "ck", None)


def _has_ck_adaln(x: torch.Tensor) -> bool:
    ck = _get_ck()
    return (
        ck is not None
        and hasattr(ck, "adaln")
        and x.is_cuda
        and not comfy.model_management.in_training
    )


def _has_ck_rms_rope_(q: torch.Tensor, k: torch.Tensor) -> bool:
    ck = _get_ck()
    return (
        ck is not None
        and hasattr(ck, "rms_rope_")
        and q.is_cuda
        and not comfy.model_management.in_training
        and not torch.is_grad_enabled()
        and not q.requires_grad
        and not k.requires_grad
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] >= 32
        and q.shape[-1] % 32 == 0
    )


def _linear_supports_fused_residual(linear: nn.Module, x: torch.Tensor) -> bool:
    """True when ``comfy.ops.linear_input_act`` genuinely fuses the residual epilogue."""
    if not hasattr(comfy.ops, "linear_input_act") or comfy.model_management.in_training:
        return False
    if getattr(linear, "comfy_force_forward", False) or getattr(linear, "_full_precision_mm", False):
        return False
    weight = getattr(linear, "weight", None)
    if isinstance(weight, comfy.quant_ops.QuantizedTensor):
        return True
    fp16_wanted = getattr(comfy.ops, "_fp16_linear_wanted", None)
    if callable(fp16_wanted) and fp16_wanted(x):
        return True
    return False


if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_add_bias_adaln_kernel(
        x_ptr,
        bias_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        stride_x: tl.constexpr,
        stride_y: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols

        x_row_ptr = x_ptr + row * stride_x + cols
        y_row_ptr = y_ptr + row * stride_y + cols

        x_val = tl.load(x_row_ptr, mask=mask, other=0.0)
        bias_val = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # Match reference `(x.float() + bias).to(x.dtype)` rounding before LayerNorm.
        updated_typed = (x_val.to(tl.float32) + bias_val).to(x_val.dtype)
        tl.store(x_row_ptr, updated_typed, mask=mask)

        xf = updated_typed.to(tl.float32)
        mean = tl.sum(xf, axis=0) / n_cols
        centered = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / n_cols
        rstd = tl.math.rsqrt(var + eps)

        scale_val = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shift_val = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = centered * rstd * (scale_val + 1.0) + shift_val
        tl.store(y_row_ptr, normed.to(x_val.dtype), mask=mask)

    @triton.jit
    def _fused_gated_residual_bias_adaln_kernel(
        res_ptr,
        out_ptr,
        gate_ptr,
        bias_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        stride_r: tl.constexpr,
        stride_o: tl.constexpr,
        stride_y: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols

        r_row_ptr = res_ptr + row * stride_r + cols
        o_row_ptr = out_ptr + row * stride_o + cols
        y_row_ptr = y_ptr + row * stride_y + cols

        res_val = tl.load(r_row_ptr, mask=mask, other=0.0)
        out_val = tl.load(o_row_ptr, mask=mask, other=0.0)
        gate_val = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # Match reference `(res.float() + gate * out.float()).type_as(res)` rounding.
        step1 = (res_val.to(tl.float32) + gate_val * out_val.to(tl.float32)).to(res_val.dtype)
        if HAS_BIAS:
            bias_val = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            updated_typed = (step1.to(tl.float32) + bias_val).to(res_val.dtype)
        else:
            updated_typed = step1
        tl.store(r_row_ptr, updated_typed, mask=mask)

        xf = updated_typed.to(tl.float32)
        mean = tl.sum(xf, axis=0) / n_cols
        centered = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / n_cols
        rstd = tl.math.rsqrt(var + eps)

        scale_val = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shift_val = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = centered * rstd * (scale_val + 1.0) + shift_val
        tl.store(y_row_ptr, normed.to(res_val.dtype), mask=mask)


_TRITON_RUNTIME_OK = _TRITON_AVAILABLE


def _can_use_triton_adaln(x: torch.Tensor) -> bool:
    return (
        _TRITON_RUNTIME_OK
        and x.is_cuda
        and not comfy.model_management.in_training
        and not torch.is_grad_enabled()
        and not x.requires_grad
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.is_contiguous()
        and x.shape[-1] <= 8192
    )


def _add_bias_and_adaln(
    x: torch.Tensor,
    bias_1d: torch.Tensor,
    scale_1d: torch.Tensor,
    shift_1d: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x_new = (x + bias)`` and ``y = adaln(x_new, scale, shift, 1e-5)`` in one pass."""
    global _TRITON_RUNTIME_OK
    if not exact_mode and _can_use_triton_adaln(x):
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        block_n = triton.next_power_of_2(n_cols)
        y = torch.empty_like(x)
        try:
            _fused_add_bias_adaln_kernel[(n_rows,)](
                x,
                bias_1d.contiguous(),
                scale_1d.contiguous(),
                shift_1d.contiguous(),
                y,
                n_cols,
                n_cols,
                n_cols,
                LAYERNORM_EPS,
                BLOCK_N=block_n,
            )
            return x, y
        except (OSError, RuntimeError):
            _TRITON_RUNTIME_OK = False

    x_new = (x.float() + bias_1d.view(1, 1, -1)).to(dtype=x.dtype)
    y = _apply_adaln(x_new, scale_1d.view(1, 1, -1), shift_1d.view(1, 1, -1), exact_mode=exact_mode)
    return x_new, y


def _gated_residual_bias_and_adaln(
    residual: torch.Tensor,
    out: torch.Tensor,
    gate_1d: torch.Tensor,
    bias_1d: torch.Tensor | None,
    scale_1d: torch.Tensor,
    shift_1d: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``res_new = res + gate * out (+ bias)`` and ``y = adaln(res_new, scale, shift)``."""
    global _TRITON_RUNTIME_OK
    if not exact_mode and _can_use_triton_adaln(residual) and out.is_contiguous() and out.shape == residual.shape:
        n_cols = residual.shape[-1]
        n_rows = residual.numel() // n_cols
        block_n = triton.next_power_of_2(n_cols)
        y = torch.empty_like(residual)
        has_bias = bias_1d is not None
        bias_arg = bias_1d.contiguous() if has_bias else gate_1d.contiguous()
        try:
            _fused_gated_residual_bias_adaln_kernel[(n_rows,)](
                residual,
                out,
                gate_1d.contiguous(),
                bias_arg,
                scale_1d.contiguous(),
                shift_1d.contiguous(),
                y,
                n_cols,
                n_cols,
                n_cols,
                n_cols,
                LAYERNORM_EPS,
                HAS_BIAS=has_bias,
                BLOCK_N=block_n,
            )
            return residual, y
        except (OSError, RuntimeError):
            _TRITON_RUNTIME_OK = False

    x_new = (residual.float() + gate_1d.view(1, 1, -1).float() * out.float()).to(dtype=residual.dtype)
    if bias_1d is not None:
        x_new = (x_new.float() + bias_1d.view(1, 1, -1)).to(dtype=residual.dtype)
    y = _apply_adaln(x_new, scale_1d.view(1, 1, -1), shift_1d.view(1, 1, -1), exact_mode=exact_mode)
    return x_new, y


def _get_freqs_cpu(dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Compute 1D RoPE frequencies on CPU to match Diffusers Kandinsky5RoPE3D bit-for-bit."""
    return torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=dim, device="cpu", dtype=torch.float32)
        / dim
    )


def build_rope_3d(
    duration: int,
    height: int,
    width: int,
    axes_dims: Sequence[int] = (32, 48, 48),
    scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
    max_period: float = 10000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build interleaved 3D RoPE matrix matching Diffusers Kandinsky5RoPE3D.

    Frequencies and trig tables are constructed on CPU in FP32 so CUDA and CPU
    never diverge by 1 ULP in ``exp``/``cos``/``sin``, then transferred once to
    ``device``. Returns shape ``[1, duration * height * width, 1, head_dim // 2, 2, 2]``
    in FP32, directly compatible with ``comfy.quant_ops.ck.rms_rope_``.
    """
    pos_t = torch.arange(duration, device="cpu", dtype=torch.float32) / float(scale_factor[0])
    pos_h = torch.arange(height, device="cpu", dtype=torch.float32) / float(scale_factor[1])
    pos_w = torch.arange(width, device="cpu", dtype=torch.float32) / float(scale_factor[2])

    args_t = torch.outer(pos_t, _get_freqs_cpu(int(axes_dims[0]) // 2, max_period))
    args_h = torch.outer(pos_h, _get_freqs_cpu(int(axes_dims[1]) // 2, max_period))
    args_w = torch.outer(pos_w, _get_freqs_cpu(int(axes_dims[2]) // 2, max_period))

    args = torch.cat(
        (
            args_t.view(1, duration, 1, 1, -1).expand(1, duration, height, width, -1),
            args_h.view(1, 1, height, 1, -1).expand(1, duration, height, width, -1),
            args_w.view(1, 1, 1, width, -1).expand(1, duration, height, width, -1),
        ),
        dim=-1,
    )
    cosine = torch.cos(args)
    sine = torch.sin(args)
    rope = torch.stack((cosine, -sine, sine, cosine), dim=-1)
    rope = rope.view(1, duration * height * width, 1, -1, 2, 2).contiguous()
    if device is not None and torch.device(device).type != "cpu":
        rope = rope.to(device=device)
    return rope


def _apply_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> torch.Tensor:
    """Adaptive LayerNorm with eps=1e-5 matching PyTorch nn.LayerNorm."""
    if not exact_mode and _has_ck_adaln(x):
        scale_t = scale.to(device=x.device, dtype=x.dtype)
        shift_t = shift.to(device=x.device, dtype=x.dtype)
        return comfy.quant_ops.ck.adaln(x, scale_t, shift_t, LAYERNORM_EPS)
    x_f = F.layer_norm(x.float(), (x.shape[-1],), eps=LAYERNORM_EPS)
    return torch.addcmul(shift.float(), x_f, scale.float() + 1.0).to(dtype=x.dtype)


def _apply_rope_eager(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    out = (freqs_cis * x_).sum(dim=-1)
    return out.reshape_as(x).to(dtype=x.dtype)


def _apply_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    query_norm: nn.Module,
    key_norm: nn.Module,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm + interleaved 3D RoPE on token-major [B, N, H, D] tensors."""
    if not exact_mode and _has_ck_rms_rope_(q, k):
        with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
            comfy.quant_ops.ck.rms_rope_(q, k, freqs_cis, q_scale, k_scale, RMSNORM_EPS)
        return q, k

    with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
        # Match Diffusers Kandinsky5AttnProcessor: round normalized Q/K to input dtype before RoPE.
        q_normed = F.rms_norm(q.float(), (q.shape[-1],), q_scale.float(), RMSNORM_EPS).to(dtype=q.dtype)
        k_normed = F.rms_norm(k.float(), (k.shape[-1],), k_scale.float(), RMSNORM_EPS).to(dtype=k.dtype)
    q_out = _apply_rope_eager(q_normed, freqs_cis)
    k_out = _apply_rope_eager(k_normed, freqs_cis)
    return q_out, k_out


def _select_table_row(table: torch.Tensor, idx_scalar: int, device: torch.device) -> torch.Tensor:
    """Slice one row before H2D transfer so offloaded tables only copy 1/19th over PCIe."""
    if table.device == device:
        return table[idx_scalar]
    return table[idx_scalar].to(device=device, non_blocking=device.type == "cuda")


class VisualEmbeddings(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        model_dim: int,
        patch_size: tuple[int, int, int],
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = operations.Linear(
            math.prod(patch_size) * visual_dim,
            model_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [B, C, T, H, W] -> [B, T', H', W', model_dim]
        x = x.movedim(1, -1)
        bsz, dur, height, width, dim = x.shape
        pt, ph, pw = self.patch_size
        x = (
            x.view(bsz, dur // pt, pt, height // ph, ph, width // pw, pw, dim)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .flatten(4, 7)
        )
        return self.in_layer(x)


class KandinskyImageSR2Attention(nn.Module):
    def __init__(
        self,
        num_channels: int,
        head_dim: int,
        fused_qkv: bool = True,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim
        self.fused_qkv = fused_qkv

        if fused_qkv:
            self.to_qkv = operations.Linear(
                num_channels, num_channels * 3, bias=True, device=device, dtype=dtype
            )
        else:
            self.to_query = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )
            self.to_key = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )
            self.to_value = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )

        self.query_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.out_layer = operations.Linear(
            num_channels, num_channels, bias=True, device=device, dtype=dtype
        )

    def compute_attention_out(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        *,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if self.fused_qkv:
            qkv = self.to_qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0]
            k = qkv[:, :, 1]
            v = qkv[:, :, 2]
        else:
            q = self.to_query(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            k = self.to_key(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            v = self.to_value(x).view(bsz, seq_len, self.num_heads, self.head_dim)

        q, k = _apply_qk_norm_rope(
            q, k, freqs_cis, self.query_norm, self.key_norm, exact_mode=exact_mode
        )

        q_c = AttentionTensorContainer(q.transpose(1, 2))
        k_c = AttentionTensorContainer(k.transpose(1, 2))
        v_c = AttentionTensorContainer(v.transpose(1, 2))
        return optimized_attention(
            q_c,
            k_c,
            v_c,
            heads=self.num_heads,
            preferred_attention=self.comfy_attention,
            skip_reshape=True,
            transformer_options=transformer_options or {},
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        *,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
    ) -> torch.Tensor:
        attn_out = self.compute_attention_out(
            x, freqs_cis, exact_mode=exact_mode, transformer_options=transformer_options
        )
        if not exact_mode and residual_scale.ndim == 1 and _linear_supports_fused_residual(self.out_layer, attn_out):
            return comfy.ops.linear_input_act(
                self.out_layer,
                attn_out,
                None,
                residual=residual,
                residual_scale=residual_scale,
            )
        out = self.out_layer(attn_out)
        if exact_mode:
            scale_f = residual_scale.view(1, 1, -1).float() if residual_scale.ndim == 1 else residual_scale.float()
            return (residual.float() + scale_f * out.float()).to(dtype=residual.dtype)
        return torch.addcmul(residual, out, residual_scale)


class KandinskyImageSR2FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        ff_dim: int,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, device=device, dtype=dtype)
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        *,
        fast_gelu: bool = False,
        exact_mode: bool = False,
    ) -> torch.Tensor:
        hidden = self.in_layer(x)
        if not exact_mode and residual_scale.ndim == 1 and _linear_supports_fused_residual(self.out_layer, hidden):
            if fast_gelu:
                return comfy.ops.linear_input_act(
                    self.out_layer,
                    hidden,
                    "gelu_tanh",
                    residual=residual,
                    residual_scale=residual_scale,
                )
            hidden = F.gelu(hidden)
            return comfy.ops.linear_input_act(
                self.out_layer,
                hidden,
                None,
                residual=residual,
                residual_scale=residual_scale,
            )
        hidden = F.gelu(hidden, approximate="tanh" if (fast_gelu and not exact_mode) else "none")
        out = self.out_layer(hidden)
        if exact_mode:
            scale_f = residual_scale.view(1, 1, -1).float() if residual_scale.ndim == 1 else residual_scale.float()
            return (residual.float() + scale_f * out.float()).to(dtype=residual.dtype)
        return torch.addcmul(residual, out, residual_scale)


class KandinskyImageSR2Block(nn.Module):
    """Pre-baked Kandinsky-ImageSR-2.0 visual block with folded FP32 modulation table."""

    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        fused_qkv: bool = True,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.self_attention = KandinskyImageSR2Attention(
            model_dim,
            head_dim,
            fused_qkv=fused_qkv,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.feed_forward = KandinskyImageSR2FeedForward(
            model_dim, ff_dim, device=device, dtype=dtype, operations=operations
        )
        # Precomputed visual_modulation(time_embed_table) in FP32: [T, 6, model_dim]
        # Order along dim 1: (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate)
        self.register_buffer(
            "modulation_table",
            torch.empty(num_timesteps, 6, model_dim, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "xattn_bias_table",
            torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32),
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        freqs_cis: torch.Tensor,
        timestep_indices: torch.Tensor,
        *,
        uniform_timestep: bool = False,
        uniform_idx: int = 0,
        fast_gelu: bool = False,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
    ) -> torch.Tensor:
        dtype = visual_embed.dtype
        dev = visual_embed.device

        if uniform_timestep:
            mod = _select_table_row(self.modulation_table, uniform_idx, dev)  # [6, D] FP32
            sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=0)
            baked_bias = _select_table_row(self.xattn_bias_table, uniform_idx, dev)  # [D] FP32

            sa_in = _apply_adaln(
                visual_embed,
                sa_scale.view(1, 1, -1),
                sa_shift.view(1, 1, -1),
                exact_mode=exact_mode,
            )

            # Quantized INT8/W4A8: fuse residual inside CUTLASS epilogue, then fuse bias+AdaLN in Triton.
            # Dense BF16: linear_input_act does not fuse residual, so fuse gate*out + residual + bias + AdaLN in Triton!
            sa_fused_residual = (
                not exact_mode and _linear_supports_fused_residual(self.self_attention.out_layer, sa_in)
            )
            if sa_fused_residual:
                visual_embed = self.self_attention(
                    sa_in,
                    freqs_cis,
                    residual=visual_embed,
                    residual_scale=sa_gate.to(dtype=dtype).contiguous(),
                    exact_mode=False,
                    transformer_options=transformer_options,
                )
                visual_embed, ff_in = _add_bias_and_adaln(
                    visual_embed, baked_bias, ff_scale, ff_shift, exact_mode=False
                )
            elif not exact_mode and _can_use_triton_adaln(visual_embed):
                attn_out = self.self_attention.compute_attention_out(
                    sa_in, freqs_cis, exact_mode=False, transformer_options=transformer_options
                )
                sa_out = self.self_attention.out_layer(attn_out)
                visual_embed, ff_in = _gated_residual_bias_and_adaln(
                    visual_embed, sa_out, sa_gate, baked_bias, ff_scale, ff_shift, exact_mode=False
                )
            else:
                visual_embed = self.self_attention(
                    sa_in,
                    freqs_cis,
                    residual=visual_embed,
                    residual_scale=sa_gate.to(dtype=dtype).contiguous(),
                    exact_mode=exact_mode,
                    transformer_options=transformer_options,
                )
                visual_embed = (visual_embed.float() + baked_bias.view(1, 1, -1)).to(dtype=dtype)
                ff_in = _apply_adaln(
                    visual_embed,
                    ff_scale.view(1, 1, -1),
                    ff_shift.view(1, 1, -1),
                    exact_mode=exact_mode,
                )

            return self.feed_forward(
                ff_in,
                residual=visual_embed,
                residual_scale=ff_gate.to(dtype=dtype).contiguous(),
                fast_gelu=fast_gelu,
                exact_mode=exact_mode,
            )

        mod = self.modulation_table.to(device=dev).index_select(0, timestep_indices)
        sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=1)
        baked_bias = (
            self.xattn_bias_table.to(device=dev).index_select(0, timestep_indices).unsqueeze(1)
        )

        sa_in = _apply_adaln(
            visual_embed, sa_scale.unsqueeze(1), sa_shift.unsqueeze(1), exact_mode=exact_mode
        )
        visual_embed = self.self_attention(
            sa_in,
            freqs_cis,
            residual=visual_embed,
            residual_scale=sa_gate.to(dtype=dtype).unsqueeze(1),
            exact_mode=exact_mode,
            transformer_options=transformer_options,
        )
        visual_embed = (visual_embed.float() + baked_bias).to(dtype=dtype)
        ff_in = _apply_adaln(
            visual_embed, ff_scale.unsqueeze(1), ff_shift.unsqueeze(1), exact_mode=exact_mode
        )
        return self.feed_forward(
            ff_in,
            residual=visual_embed,
            residual_scale=ff_gate.to(dtype=dtype).unsqueeze(1),
            fast_gelu=fast_gelu,
            exact_mode=exact_mode,
        )


class OutLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        visual_dim: int,
        patch_size: tuple[int, int, int],
        num_timesteps: int,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.register_buffer(
            "modulation_table",
            torch.empty(num_timesteps, 2, model_dim, device=device, dtype=torch.float32),
        )
        self.out_layer = operations.Linear(
            model_dim,
            math.prod(patch_size) * visual_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        visual_shape: tuple[int, int, int, int],
        timestep_indices: torch.Tensor,
        *,
        uniform_timestep: bool = False,
        uniform_idx: int = 0,
        exact_mode: bool = False,
    ) -> torch.Tensor:
        if uniform_timestep:
            mod = _select_table_row(self.modulation_table, uniform_idx, visual_embed.device)
            shift, scale = mod.unbind(dim=0)
            visual_embed = _apply_adaln(
                visual_embed,
                scale.view(1, 1, -1),
                shift.view(1, 1, -1),
                exact_mode=exact_mode,
            )
        else:
            mod = self.modulation_table.to(device=visual_embed.device).index_select(0, timestep_indices)
            shift, scale = mod.unbind(dim=1)
            visual_embed = _apply_adaln(
                visual_embed,
                scale.unsqueeze(1),
                shift.unsqueeze(1),
                exact_mode=exact_mode,
            )
        x = self.out_layer(visual_embed)

        bsz, dur, height, width = visual_shape
        pt, ph, pw = self.patch_size
        out_dim = x.shape[-1] // (pt * ph * pw)
        # Matches Kandinsky5OutLayer: [B, T', H', W', out_dim, pt, ph, pw] -> [B, out_dim, T, H, W]
        x = x.view(bsz, dur, height, width, out_dim, pt, ph, pw)
        return (
            x.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .flatten(2, 3)
            .flatten(3, 4)
            .flatten(4, 5)
        )


class KandinskyImageSR2Transformer(nn.Module):
    """Native ComfyUI Kandinsky-ImageSR-2.0 visual DiT."""

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        patch_size: Sequence[int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: Sequence[int] = (32, 48, 48),
        baked_timesteps: Sequence[float] = DEFAULT_BAKED_TIMESTEPS,
        baked_latent_size: int = 128,
        scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
        fused_qkv: bool = True,
        fast_gelu_fusion: bool = False,
        exact_mode: bool = False,
        dtype=None,
        device=None,
        operations=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.in_visual_dim = int(in_visual_dim)
        self.out_visual_dim = int(out_visual_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.model_dim = int(model_dim)
        self.ff_dim = int(ff_dim)
        self.num_visual_blocks = int(num_visual_blocks)
        self.axes_dims = tuple(int(v) for v in axes_dims)
        self.head_dim = sum(self.axes_dims)
        self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)
        self.scale_factor = tuple(float(v) for v in scale_factor)
        self.fused_qkv = bool(fused_qkv)
        self.fast_gelu_fusion = bool(fast_gelu_fusion)
        self.exact_mode = bool(exact_mode)
        self.dtype = dtype

        num_t = len(self.baked_timesteps)
        self.visual_embeddings = VisualEmbeddings(
            self.in_visual_dim,
            self.model_dim,
            self.patch_size,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSR2Block(
                    self.model_dim,
                    self.ff_dim,
                    self.head_dim,
                    num_t,
                    fused_qkv=self.fused_qkv,
                    device=device,
                    dtype=dtype,
                    operations=operations,
                )
                for _ in range(self.num_visual_blocks)
            ]
        )
        self.out_layer = OutLayer(
            self.model_dim,
            self.out_visual_dim,
            self.patch_size,
            num_t,
            device=device,
            dtype=dtype,
            operations=operations,
        )

    def resolve_timestep_index(self, timestep: float) -> int:
        best_idx = -1
        best_dist = float("inf")
        for idx, value in enumerate(self.baked_timesteps):
            dist = abs(timestep - value)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_dist > 1e-6:
            raise ValueError(
                f"timestep {timestep} is not in baked_timesteps: {list(self.baked_timesteps)}"
            )
        return best_idx

    def _timestep_indices(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.dtype in (torch.int32, torch.int64):
            return timestep.to(dtype=torch.long)
        values = timestep.detach().float().cpu().tolist()
        if isinstance(values, float):
            values = [values]
        indices = []
        for raw in values:
            t_val = raw / 1000.0 if raw > 1.0 else raw
            indices.append(self.resolve_timestep_index(t_val))
        return torch.tensor(indices, device=timestep.device, dtype=torch.long)

    def _forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        transformer_options: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        opts = dict(transformer_options) if transformer_options else {}
        original_dims = x.ndim
        if original_dims == 4:
            x = x.unsqueeze(2)
        bsz, _, dur, height, width = x.shape

        timestep_indices = self._timestep_indices(timestep)
        uniform_timestep = bool(
            timestep_indices.numel() == 1 or (timestep_indices == timestep_indices[0]).all().item()
        )
        uniform_idx = int(timestep_indices[0].item()) if uniform_timestep else 0

        visual_embed = self.visual_embeddings(x)
        visual_shape = (
            bsz,
            visual_embed.shape[1],
            visual_embed.shape[2],
            visual_embed.shape[3],
        )
        visual_embed = visual_embed.flatten(1, 3)

        if freqs_cis is None:
            freqs_cis = build_rope_3d(
                visual_shape[1],
                visual_shape[2],
                visual_shape[3],
                axes_dims=self.axes_dims,
                scale_factor=self.scale_factor,
                device=x.device,
            )

        exact_mode = bool(opts.get("exact_mode", self.exact_mode))
        fast_gelu = False if exact_mode else bool(opts.get("fast_gelu_fusion", self.fast_gelu_fusion))
        opts["total_blocks"] = self.num_visual_blocks
        opts["block_type"] = "visual"

        prefetch_queue = None
        if (
            _model_prefetch is not None
            and x.device.type == "cuda"
            and not getattr(self.visual_embeddings.in_layer, "comfy_force_forward", False)
            and opts.get("prefetch_dynamic_vbars", True)
        ):
            prefetch_opts = dict(opts)
            prefetch_opts["prefetch_dynamic_vbars"] = True
            units = list(self.visual_transformer_blocks) + [self.out_layer]
            prefetch_queue = _model_prefetch.make_prefetch_queue(units, x.device, prefetch_opts)

        try:
            for i, block in enumerate(self.visual_transformer_blocks):
                opts["block_index"] = i
                if prefetch_queue is not None:
                    _model_prefetch.prefetch_queue_pop(
                        prefetch_queue, x.device, block, visual_embed.dtype
                    )
                visual_embed = block(
                    visual_embed,
                    freqs_cis,
                    timestep_indices,
                    uniform_timestep=uniform_timestep,
                    uniform_idx=uniform_idx,
                    fast_gelu=fast_gelu,
                    exact_mode=exact_mode,
                    transformer_options=opts,
                )

            if prefetch_queue is not None:
                _model_prefetch.prefetch_queue_pop(
                    prefetch_queue, x.device, self.out_layer, visual_embed.dtype
                )
            out = self.out_layer(
                visual_embed,
                visual_shape,
                timestep_indices,
                uniform_timestep=uniform_timestep,
                uniform_idx=uniform_idx,
                exact_mode=exact_mode,
            )
        finally:
            if prefetch_queue is not None and len(prefetch_queue) > 0:
                if len(prefetch_queue) > 2:
                    del prefetch_queue[1:-1]
                _model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)

        if original_dims == 4:
            out = out.squeeze(2)
        return out

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        transformer_options: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        opts = transformer_options or {}
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(
                comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, opts
            ),
        ).execute(x, timestep, freqs_cis=freqs_cis, transformer_options=opts, **kwargs)
