# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""LayerNorm and RMSNorm operations for JAX."""

from functools import partial

import jax
import jax.numpy as jnp

from . import cpp_extensions as tex

from .quantize import (
    Quantizer,
)


def canonicalize_norm_type(x):
    """Convert normalization type string to canonical form.

    Args:
        x: Input normalization type string

    Returns:
        Canonicalized normalization type string
    """
    canonicalized = x.lower().strip().replace("-", "").replace("_", "")
    if canonicalized not in ["layernorm", "rmsnorm"]:
        raise ValueError(
            f"Unsupported normalization type '{x}' (canonicalized: '{canonicalized}'). "
            "Valid options are: 'layernorm', 'rmsnorm'."
        )
    return canonicalized


def layernorm(
    x: jnp.ndarray,
    gamma: jnp.ndarray,
    beta: jnp.ndarray,
    norm_type: str,
    zero_centered_gamma: bool = False,
    epsilon: float = 1e-6,
    quantizer: Quantizer = None,
    out_dtype=None,
):
    """Apply LayerNorm or RMSNorm over the last dimension, with optional output quantization.

    Normalized values may be rounded before quantization.

    Args:
        x: Input tensor to normalize.
        gamma: Per-feature scale.
        beta: Per-feature shift for LayerNorm.
        norm_type: Either "layernorm" or "rmsnorm".
        zero_centered_gamma: Use 1 + gamma as the scale. RMSNorm requires False.
        epsilon: Constant added before taking the reciprocal square root.
        quantizer: Optional output quantizer.
        out_dtype: FP32, FP16 or BF16. Defaults to the input dtype.

    Returns:
        Normalized output in out_dtype, dequantized if a quantizer was supplied.
    """
    out_dtype = jax.dtypes.canonicalize_dtype(x.dtype if out_dtype is None else out_dtype)
    if out_dtype not in (jnp.float32, jnp.float16, jnp.bfloat16):
        raise ValueError(f"Normalization out_dtype must be FP32, FP16 or BF16, got {out_dtype}")
    output = _layernorm(
        x, gamma, beta, norm_type, zero_centered_gamma, epsilon, quantizer, out_dtype
    )
    return output


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 7))
def _layernorm(x, gamma, beta, norm_type: str, zero_centered_gamma, epsilon, quantizer, out_dtype):
    """Apply normalization with its custom gradient rule."""
    output, _ = _layernorm_fwd_rule(
        x, gamma, beta, norm_type, zero_centered_gamma, epsilon, quantizer, out_dtype
    )
    return output


def _layernorm_fwd_rule(
    x, gamma, beta, norm_type: str, zero_centered_gamma, epsilon, quantizer, out_dtype
):
    """Return the output and the operands and statistics needed by backward."""

    norm_type = canonicalize_norm_type(norm_type)
    output, mu, rsigma = tex.normalization_fwd(
        x, gamma, beta, zero_centered_gamma, epsilon, norm_type, quantizer, out_dtype=out_dtype
    )
    # This is a no-op for higher-precision tensors
    output = output.dequantize()

    return output, (x, mu, rsigma, gamma, beta, quantizer)


def _layernorm_bwd_rule(norm_type, zero_centered_gamma, epsilon, out_dtype, ctx, dz):
    """Compute gradients for the input and affine parameters."""
    del out_dtype
    x, mu, rsigma, gamma, beta, quantizer = ctx

    dx, dgamma, dbeta = tex.normalization_bwd(
        dz, x, mu, rsigma, gamma, beta, zero_centered_gamma, epsilon, norm_type
    )
    return dx, dgamma, dbeta, quantizer


_layernorm.defvjp(_layernorm_fwd_rule, _layernorm_bwd_rule)
