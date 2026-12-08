# coding=utf-8
"""Reference fake-quant for the KIVI KV cache (M2).

This module is the *numerical* reference for the M2 prototype.  It mirrors
``quant/new_pack.py`` exactly but stays in plain PyTorch, so it runs on CPU and
needs neither Triton nor the ``kivi_gemv`` CUDA extension:

- K is quantised **per channel**: groups are taken along the token axis for
  every ``(batch, kv_head, head_dim)`` channel, i.e. the input is transposed to
  ``[B, nh, D, T]`` and grouped along ``T`` (``quant_and_pack_kcache``).
- V is quantised **per token**: groups are taken along ``head_dim`` for every
  ``(batch, kv_head, token)`` (``quant_and_pack_vcache``).
- Both use the asymmetric min/max grid ``q = round((x - mn) / scale)`` with
  ``scale = (mx - mn) / (2**bits - 1)`` and reconstruct
  ``x_hat = q * scale + mn``.

``fake_quantize_kv`` returns the full-precision tensors that would be *read*
after dequantisation.  Protection is scale-preserving: quantisation parameters
are computed from the original tensor (all tokens, including protected ones),
then the protected rows/columns are overwritten with their original FP values.
That matches ``docs/KV Cache量化优化.md`` §4.7.

The functions are pure: inputs are never modified and no global state changes.
``unpack_and_dequant_*`` from ``quant/new_pack.py`` is used in tests as the
ground truth, so any future change to the packing code that alters the numbers
will surface as a test failure here.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

__all__ = [
    "apply_k_protection",
    "apply_v_protection",
    "dequantize_k_codes",
    "dequantize_v_codes",
    "fake_quantize_k",
    "fake_quantize_kv",
    "fake_quantize_v",
    "kivi_reconstruction_error",
    "quantize_k_codes",
    "quantize_v_codes",
]


def _check_common(name: str, tensor: torch.Tensor, group_size: int, bits: int) -> None:
    if tensor.dim() != 4:
        raise ValueError(
            f"{name} must be [batch, heads, seq, head_dim], got "
            f"{tuple(tensor.shape)}"
        )
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4 or 8, got {bits}")
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 1:
        raise ValueError(f"group_size must be a positive int, got {group_size}")


def _quantize_groups(data: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric min/max quantiser over the last axis.

    Returns ``(codes uint8, scale, mn)`` where ``scale``/``mn`` have one fewer
    dimension than ``data`` (the group axis is the squeezed one).
    """
    mn = data.amin(dim=-1, keepdim=True)
    mx = data.amax(dim=-1, keepdim=True)
    max_int = 2 ** bits - 1
    scale = (mx - mn) / max_int
    # A constant group has scale 0.  The limit is 0 * 0 + mn = mn; return that
    # instead of propagating 0/0 = NaN.  (KIVI never hits this for post-RoPE K
    # groups, but repeated identical tokens can make it degenerate.)
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = ((data - mn) / safe_scale).clamp(0, max_int).round()
    codes = torch.where(scale == 0, torch.zeros_like(codes), codes)
    # All KIVI bit widths (2/4/8) fit in uint8, so codes survive compaction
    # and can be packed later without changing the numerical grid.
    return codes.to(torch.uint8), scale.squeeze(-1), mn.squeeze(-1)


def quantize_k_codes(
    key: torch.Tensor,
    group_size: int,
    bits: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantise K into per-channel integer codes (M5 compressed pool).

    Args:
        key: post-RoPE keys ``[B, nh, T, head_dim]``; ``T`` must be a multiple
            of ``group_size``.
        group_size: tokens per group (groups run along the token axis).
        bits: 2, 4 or 8.

    Returns:
        ``(codes [B, nh, head_dim, T] uint8,
           scale [B, nh, head_dim, T/group_size],
           mn [B, nh, head_dim, T/group_size])``.

    The quantisation grid is exactly the one :func:`fake_quantize_k` uses, so
    dequantising the codes reproduces the reference values bit for bit.
    """
    _check_common("key", key, group_size, bits)
    batch, heads, seq_len, head_dim = key.shape
    if seq_len % group_size != 0:
        raise ValueError(
            f"key sequence length {seq_len} must be a multiple of group_size "
            f"{group_size}"
        )
    num_groups = seq_len // group_size
    data = key.transpose(2, 3).reshape(
        batch, heads, head_dim, num_groups, group_size
    )
    codes, scale, mn = _quantize_groups(data, bits)
    codes = codes.reshape(batch, heads, head_dim, seq_len)
    return codes, scale, mn


def dequantize_k_codes(
    codes: torch.Tensor,
    scale: torch.Tensor,
    mn: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Dequantise dense K codes ``[B, nh, D, T]`` to ``[B, nh, T, D]``."""
    if codes.dim() != 4:
        raise ValueError(
            f"codes must be [batch, heads, head_dim, T], got {tuple(codes.shape)}"
        )
    batch, heads, head_dim, seq_len = codes.shape
    if group_size < 1 or seq_len % group_size != 0:
        raise ValueError(
            f"T={seq_len} must be a positive multiple of group_size={group_size}"
        )
    num_groups = seq_len // group_size
    if tuple(scale.shape) != (batch, heads, head_dim, num_groups):
        raise ValueError(
            f"scale shape {tuple(scale.shape)} does not match codes "
            f"{tuple(codes.shape)} with group_size={group_size}"
        )
    if scale.shape != mn.shape:
        raise ValueError(
            f"scale {tuple(scale.shape)} and mn {tuple(mn.shape)} must match"
        )
    data = codes.reshape(batch, heads, head_dim, num_groups, group_size)
    # ``unpack_and_dequant_kcache`` casts the integer code to float16 before
    # applying scale/mn; mirror that dtype promotion exactly.
    dequantized = data.to(torch.float16) * scale.unsqueeze(-1) + mn.unsqueeze(-1)
    return dequantized.reshape(batch, heads, head_dim, seq_len).transpose(2, 3)


# k的fake-quant：沿token分组，token维度量化后立即反量化
def fake_quantize_k(
    key: torch.Tensor,
    group_size: int,
    bits: int,
) -> torch.Tensor:
    """KIVI per-channel K quantise→dequantise.

    Args:
        key: post-RoPE keys ``[B, nh, T, head_dim]``.  ``T`` must be a multiple
            of ``group_size`` (the KIVI cache slice contract).
        group_size: tokens per quantisation group.
        bits: 2, 4 or 8.

    Returns:
        ``[B, nh, T, head_dim]`` dequantised keys with the same dtype as the
        input (``float16`` produces the fused-kernel-like values).
    """
    codes, scale, mn = quantize_k_codes(key, group_size, bits)
    return dequantize_k_codes(codes, scale, mn, group_size)


def quantize_v_codes(
    value: torch.Tensor,
    group_size: int,
    bits: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantise V into per-token integer codes (M5 compressed pool).

    Args:
        value: values ``[B, nh, T, head_dim]``; ``head_dim`` must be a multiple
            of ``group_size``.
        group_size: channels per group (groups run along ``head_dim``).
        bits: 2, 4 or 8.

    Returns:
        ``(codes [B, nh, T, D] uint8, scale [B, nh, T, D/group_size],
           mn [B, nh, T, D/group_size])``.
    """
    _check_common("value", value, group_size, bits)
    head_dim = value.shape[-1]
    if head_dim % group_size != 0:
        raise ValueError(
            f"head_dim {head_dim} must be a multiple of group_size {group_size}"
        )
    num_groups = head_dim // group_size
    data = value.reshape(*value.shape[:-1], num_groups, group_size)
    codes, scale, mn = _quantize_groups(data, bits)
    return codes.reshape(*value.shape), scale, mn


def dequantize_v_codes(
    codes: torch.Tensor,
    scale: torch.Tensor,
    mn: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Dequantise dense V codes ``[B, nh, T, D]`` back to values."""
    if codes.dim() != 4:
        raise ValueError(
            f"codes must be [batch, heads, T, head_dim], got {tuple(codes.shape)}"
        )
    batch, heads, seq_len, head_dim = codes.shape
    if group_size < 1 or head_dim % group_size != 0:
        raise ValueError(
            f"head_dim={head_dim} must be a positive multiple of "
            f"group_size={group_size}"
        )
    num_groups = head_dim // group_size
    expected = (batch, heads, seq_len, num_groups)
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"scale shape {tuple(scale.shape)} does not match codes "
            f"{tuple(codes.shape)} with group_size={group_size}"
        )
    if scale.shape != mn.shape:
        raise ValueError(
            f"scale {tuple(scale.shape)} and mn {tuple(mn.shape)} must match"
        )
    data = codes.reshape(batch, heads, seq_len, num_groups, group_size)
    dequantized = data.to(torch.float16) * scale.unsqueeze(-1) + mn.unsqueeze(-1)
    return dequantized.reshape(batch, heads, seq_len, head_dim)


def fake_quantize_v(
    value: torch.Tensor,
    group_size: int,
    bits: int,
) -> torch.Tensor:
    """KIVI per-token V quantise→dequantise.

    Args:
        value: values ``[B, nh, T, head_dim]``.  ``head_dim`` must be a
            multiple of ``group_size``.
        group_size: channels per quantisation group.
        bits: 2, 4 or 8.

    Returns:
        ``[B, nh, T, head_dim]`` dequantised values.
    """
    codes, scale, mn = quantize_v_codes(value, group_size, bits)
    return dequantize_v_codes(codes, scale, mn, group_size)


def fake_quantize_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    group_size: int,
    k_bits: int,
    v_bits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply :func:`fake_quantize_k` and :func:`fake_quantize_v` together."""
    return (
        fake_quantize_k(key, group_size, k_bits),
        fake_quantize_v(value, group_size, v_bits),
    )


def _protected_positions(
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    batch: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalise protected indices to ``(indices [B, P], mask [B, P])``."""
    if indices is None:
        empty = torch.empty((batch, 0), dtype=torch.long, device=device)
        return empty, empty.bool()
    indices = torch.as_tensor(indices, dtype=torch.long, device=device)
    if indices.dim() == 1:
        indices = indices.unsqueeze(0).expand(batch, -1)
    if indices.dim() != 2 or indices.shape[0] != batch:
        raise ValueError(
            f"protected indices must be [batch, P] or [P], got "
            f"{tuple(indices.shape)} for batch={batch}"
        )
    if mask is None:
        mask = indices >= 0
    else:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
        if mask.shape != indices.shape:
            raise ValueError(
                f"protected mask {tuple(mask.shape)} must match indices "
                f"{tuple(indices.shape)}"
            )
        mask = mask & (indices >= 0)
    if (mask & ((indices < 0) | (indices >= seq_len))).any():
        raise ValueError("protected indices are out of range")
    return indices, mask


def apply_k_protection(
    dequantized: torch.Tensor,
    original: torch.Tensor,
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Overwrite protected token rows with the original FP keys.

    Args:
        dequantized: fake-quantised keys ``[B, nh, T, D]``.
        original: pre-quantisation keys ``[B, nh, T, D]``.
        indices: absolute token positions ``[B, P]`` (``-1`` = padding).
        mask: optional valid mask ``[B, P]``.

    Returns:
        A new tensor; inputs are not modified.
    """
    if dequantized.shape != original.shape:
        raise ValueError(
            f"dequantized {tuple(dequantized.shape)} and original "
            f"{tuple(original.shape)} must match"
        )
    indices, mask = _protected_positions(
        indices, mask, original.shape[0], original.shape[2], original.device
    )
    output = dequantized.clone()
    for batch_index in range(original.shape[0]):
        positions = indices[batch_index][mask[batch_index]]
        if positions.numel():
            output[batch_index, :, positions, :] = original[
                batch_index, :, positions, :
            ].to(output.dtype)
    return output


def apply_v_protection(
    dequantized: torch.Tensor,
    original: torch.Tensor,
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Overwrite protected token columns with the original FP values.

    V is per-token, so protection is a token-axis overwrite just like K.
    """
    return apply_k_protection(dequantized, original, indices, mask)


def kivi_reconstruction_error(
    key: torch.Tensor,
    value: torch.Tensor,
    group_size: int,
    k_bits: int,
    v_bits: int,
    indices: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Normalised KIVI reconstruction error (the design's ``E_l`` pieces).

    ``E = ||x_hat - x||_2^2 / ||x||_2^2`` per batch item.  When protected
    indices are supplied, the error is measured on the *mixed* cache (protected
    rows kept FP, everything else fake-quantised), which is the error the
    protection mechanism actually leaves behind.

    Returns a dict with ``e_k``, ``e_v`` and ``e_total`` tensors of shape
    ``[batch]`` plus the integer token count used in the denominator.
    """
    key_hat = fake_quantize_k(key, group_size, k_bits)
    value_hat = fake_quantize_v(value, group_size, v_bits)
    if indices is not None:
        key_hat = apply_k_protection(key_hat, key, indices, mask)
        value_hat = apply_v_protection(value_hat, value, indices, mask)
    key_error = ((key_hat.float() - key.float()) ** 2).sum(dim=(1, 2, 3))
    value_error = ((value_hat.float() - value.float()) ** 2).sum(dim=(1, 2, 3))
    key_norm = (key.float() ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-12)
    value_norm = (value.float() ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-12)
    e_k = key_error / key_norm
    e_v = value_error / value_norm
    return {
        "e_k": e_k,
        "e_v": e_v,
        "e_total": e_k + e_v,
        "tokens": torch.tensor(key.shape[2], device=key.device),
    }
