# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch normalization integration tests for quantizer semantics, autograd and CUDA graphs."""

import contextlib
import ctypes
import importlib
import os
from functools import partial

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common import _get_shared_object_file, recipe
from transformer_engine.pytorch import (
    Float8BlockQuantizer,
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    MXFP8Quantizer,
    NVFP4Quantizer,
)
from transformer_engine.pytorch.utils import is_non_tn_fp8_gemm_supported

CORE_LIB = ctypes.CDLL(str(_get_shared_object_file("core")))
CORE_LIB.nvte_enable_cudnn_norm_fwd.argtypes = [ctypes.c_bool]
CORE_LIB.nvte_enable_cudnn_norm_bwd.argtypes = [ctypes.c_bool]
CORE_LIB.nvte_set_cutedsl_backend.argtypes = [ctypes.c_int]
EPS = 1e-5
SM8X_NORM_CAPABILITIES = ((8, 0), (8, 6), (8, 9))
NORMS = ["layernorm", "rmsnorm"]
TORCH_TO_TE = {
    torch.bfloat16: tex.DType.kBFloat16,
    torch.float16: tex.DType.kFloat16,
    torch.float32: tex.DType.kFloat32,
}

mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
cutedsl_enabled = os.getenv("NVTE_ENABLE_CUTEDSL_BACKEND", "1") != "0"


def make_inputs(norm, rows, cols, dtype=torch.bfloat16, seed=1234):
    """(x, gamma, beta) with rows of different scales and means, gamma around 1."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = 1 + 3 * torch.rand(rows, 1, device="cuda", generator=gen)
    x = torch.randn(rows, cols, device="cuda", generator=gen) * scale
    x = x + 2 * torch.randn(rows, 1, device="cuda", generator=gen)
    gamma = 1 + 0.5 * torch.randn(cols, device="cuda", generator=gen)
    beta = 0.5 * torch.randn(cols, device="cuda", generator=gen)
    return x.to(dtype), gamma.to(dtype), (beta.to(dtype) if norm == "layernorm" else None)


def norm_fwd(norm, x, gamma, beta, quantizer, otype=None, with_stats=True, eps=EPS, sm_margin=0):
    """tex.layernorm_fwd / tex.rmsnorm_fwd: (output, mu, rsigma); mu is None for RMSNorm."""
    otype = TORCH_TO_TE[x.dtype] if otype is None else otype
    if norm == "layernorm":
        out = tex.layernorm_fwd(
            x, gamma, beta, eps, None, quantizer, otype, sm_margin, False, with_stats
        )
    else:
        out = tex.rmsnorm_fwd(x, gamma, eps, None, quantizer, otype, sm_margin, False, with_stats)
    torch.cuda.synchronize()
    return out


BUFFERS = (
    "_data",
    "_transpose",
    "_rowwise_data",
    "_columnwise_data",
    "_scale_inv",
    "_rowwise_scale_inv",
    "_columnwise_scale_inv",
    "_amax_rowwise",
    "_amax_columnwise",
)

_group = []


def single_process_group():
    """A group of one process (its amax reduction changes nothing, but it is performed)."""
    if not _group:
        import torch.distributed as dist  # pylint: disable=import-outside-toplevel

        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 2000}",
                world_size=1,
                rank=0,
                device_id=torch.device("cuda", torch.cuda.current_device()),
            )
        _group.append(dist.new_group([0]))
    return _group[0]


# Factories defer CUDA and process group setup until a test runs.
make_fp8_current_quantizer = partial(Float8CurrentScalingQuantizer, tex.DType.kFloat8E4M3, "cuda")
QUANTIZER_CASES = {
    "fp8_current": ("fp8", make_fp8_current_quantizer),
    "fp8_current_row": ("fp8", partial(make_fp8_current_quantizer, columnwise=False)),
    "fp8_current_pow2": (
        "fp8",
        partial(make_fp8_current_quantizer, columnwise=False, force_pow_2_scales=True),
    ),
    "fp8_current_epsilon": (
        "fp8",
        partial(make_fp8_current_quantizer, columnwise=False, amax_epsilon=2.0),
    ),
    "fp8_current_amax_reduction": (
        "fp8",
        lambda: make_fp8_current_quantizer(
            columnwise=False,
            with_amax_reduction=True,
            amax_reduction_group=single_process_group(),
        ),
    ),
    "fp8_block_1d": (
        "fp8",
        lambda: Float8BlockQuantizer(
            tex.DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=1
        ),
    ),
    "mxfp8": ("mxfp8", lambda: MXFP8Quantizer(tex.DType.kFloat8E4M3)),
    "mxfp8_2d": ("mxfp8", lambda: MXFP8Quantizer(tex.DType.kFloat8E4M3, with_2d_quantization=True)),
    "nvfp4_row": ("nvfp4", lambda: NVFP4Quantizer(rowwise=True, columnwise=False)),
    "nvfp4_rowcol": ("nvfp4", lambda: NVFP4Quantizer(rowwise=True, columnwise=True)),
    "nvfp4_2d": ("nvfp4", lambda: NVFP4Quantizer(columnwise=False, with_2d_quantization=True)),
    "nvfp4_stochastic_rounding": (
        "nvfp4",
        lambda: NVFP4Quantizer(columnwise=True, stochastic_rounding=True),
    ),
    "nvfp4_4over6": (
        "nvfp4",
        lambda: NVFP4Quantizer(columnwise=False, nvfp4_use_4over6=True, nvfp4_e4m3_max=256),
    ),
    "nvfp4_row_scaled": ("nvfp4", lambda: NVFP4Quantizer(columnwise=False, row_scaled_nvfp4=True)),
    "nvfp4_no_second_level_scale": (
        "nvfp4",
        lambda: NVFP4Quantizer(columnwise=False, disable_second_level_scale=True),
    ),
    "nvfp4_rht": (
        "nvfp4",
        lambda: NVFP4Quantizer(columnwise=True, with_rht=True, with_post_rht_amax=True),
    ),
    "nvfp4_amax_reduction": (
        "nvfp4",
        lambda: NVFP4Quantizer(
            columnwise=False, with_amax_reduction=True, amax_reduction_group=single_process_group()
        ),
    ),
}

QUANTIZER_SUPPORT = {
    "fp8": (fp8_available, reason_for_no_fp8),
    "mxfp8": (mxfp8_available, reason_for_no_mxfp8),
    "nvfp4": (nvfp4_available, reason_for_no_nvfp4),
}


def make_quantizer(name):
    return None if name == "bf16" else QUANTIZER_CASES[name][1]()


def alternating_unit_input(rows, cols, dtype):
    x = (1 - 2 * (torch.arange(cols, device="cuda") % 2)).expand(rows, cols)
    return x.to(dtype).contiguous()


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("name", list(QUANTIZER_CASES))
@pytest.mark.parametrize(
    ("input_dtype", "output_dtype"),
    [(torch.bfloat16, torch.float16), (torch.float32, torch.float32)],
)
def test_norm_quantizer_integration(norm, name, input_dtype, output_dtype):
    """Quantized metadata follows the request and staged quantization uses the storage dtype."""
    kind, factory = QUANTIZER_CASES[name]
    supported, reason = QUANTIZER_SUPPORT[kind]
    if not supported:
        pytest.skip(reason)
    # Use exactly representable statistics so amaxes and payloads isolate the storage dtype.
    rows, cols = 256, 2048
    x = alternating_unit_input(rows, cols, input_dtype)
    gamma = torch.linspace(0.5, 1.7, cols, device="cuda", dtype=input_dtype)
    beta = torch.zeros_like(gamma) if norm == "layernorm" else None
    quantizer = factory()
    torch.manual_seed(7)
    expects_fallback = name in (
        "fp8_block_1d",
        "nvfp4_rowcol",
        "nvfp4_row_scaled",
        "nvfp4_no_second_level_scale",
    )
    with allow_cutedsl_fallback(expects_fallback), cudnn_norm_fwd(False):
        out, _, _ = norm_fwd(
            norm, x, gamma, beta, quantizer, otype=TORCH_TO_TE[output_dtype], eps=0.0
        )
    assert out.dtype == output_dtype
    reference_values = (x.float() * gamma.float()).to(torch.bfloat16)
    torch.manual_seed(7)
    reference = quantizer(reference_values)
    torch.cuda.synchronize()
    if name in ("fp8_current", "fp8_current_row", "mxfp8", "nvfp4_row"):
        # Both fused FP32 affine values and values rounded through BF16 are valid here.
        actual = out.dequantize(dtype=torch.float32)
        fused_reference = quantizer(x.float() * gamma.float())
        assert any(
            torch.allclose(actual, candidate.dequantize(dtype=torch.float32), atol=1e-7, rtol=1e-6)
            for candidate in (reference, fused_reference)
        )
        return
    assert_quantized_buffers_equal(out, reference)


def assert_quantized_buffers_equal(out, reference):
    """Compare all buffers allocated by the quantizer."""
    compared = 0
    for buffer in BUFFERS:
        expected = getattr(reference, buffer, None)
        if expected is None:
            continue
        actual = getattr(out, buffer)
        assert actual is not None, buffer
        assert torch.equal(
            actual.view(torch.uint8) if actual.dtype != torch.uint8 else actual,
            expected.view(torch.uint8) if expected.dtype != torch.uint8 else expected,
        ), f"{buffer} differs"
        compared += 1
    assert compared >= 2


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize(
    ("name", "supported", "reason"),
    [
        ("fp8_current_pow2", *QUANTIZER_SUPPORT["fp8"]),
        ("mxfp8_2d", *QUANTIZER_SUPPORT["mxfp8"]),
        ("nvfp4_rowcol", *QUANTIZER_SUPPORT["nvfp4"]),
    ],
)
def test_norm_quantization_of_bf16_random_inputs(norm, name, supported, reason):
    """Separate quantization matches the BF16 normalization for random inputs."""
    if not supported:
        pytest.skip(reason)
    x, gamma, beta = make_inputs(norm, 256, 2048)
    quantizer = make_quantizer(name)
    with allow_cutedsl_fallback(name == "nvfp4_rowcol"), cudnn_norm_fwd(False):
        out, _, _ = norm_fwd(norm, x, gamma, beta, quantizer)
        hp, _, _ = norm_fwd(norm, x, gamma, beta, None)
    assert_quantized_buffers_equal(out, quantizer(hp))


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("norm", NORMS)
def test_norm_current_scaling_with_fp16_temporary(norm):
    """The explicit split keeps the FP16 affine precision with FP32 output metadata."""
    rows, cols = 64, 128
    x = alternating_unit_input(rows, cols, torch.float16)
    gamma = torch.zeros(cols, device="cuda", dtype=torch.float16)
    gamma[0], gamma[1] = 1 + 1 / 1024, 1973 / 4096
    beta = torch.zeros_like(gamma) if norm == "layernorm" else None
    quantizer = make_quantizer("fp8_current_amax_reduction")
    with cudnn_norm_fwd(False):
        out, _, _ = norm_fwd(norm, x, gamma, beta, quantizer, otype=tex.DType.kFloat32, eps=0.0)
    assert out.dtype == torch.float32
    expected_scale_inv = torch.full_like(out._scale_inv, (1 + 1 / 1024) / 448)
    torch.testing.assert_close(out._scale_inv, expected_scale_inv, atol=0, rtol=2e-7)
    payload = out._data.view(torch.float8_e4m3fn).float()
    expected = torch.tensor([448.0, -208.0], device="cuda").expand(rows, 2)
    assert torch.equal(payload[:, :2], expected)


@pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_norm_rht_with_fp16_input(norm, output_dtype):
    """The RHT operand stays BF16 with an FP16 input and either logical output dtype."""
    if not cutedsl_enabled:
        pytest.skip("An FP16-input, BF16-output normalization requires CuTeDSL with cuDNN disabled")
    x, gamma, beta = make_inputs(norm, 256, 2048, dtype=torch.float16)
    quantizer = make_quantizer("nvfp4_rht")
    with cudnn_norm_fwd(False):
        out, _, _ = norm_fwd(norm, x, gamma, beta, quantizer, otype=TORCH_TO_TE[output_dtype])
        hp, _, _ = norm_fwd(norm, x, gamma, beta, None, otype=tex.DType.kBFloat16)
    reference = quantizer(hp)
    assert out.dtype == output_dtype
    torch.testing.assert_close(
        out.dequantize(dtype=torch.float32),
        reference.dequantize(dtype=torch.float32),
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(
    is_non_tn_fp8_gemm_supported(), reason="The quantizer allocates rowwise data on this device"
)
@pytest.mark.parametrize("norm", NORMS)
def test_columnwise_only_per_tensor_fp8(norm):
    x, gamma, beta = make_inputs(norm, 128, 1024)
    quantizer = make_fp8_current_quantizer(rowwise=False, columnwise=True)
    with pytest.raises(RuntimeError, match="Columnwise-only per-tensor FP8 quantization"):
        norm_fwd(norm, x, gamma, beta, quantizer)


def values(out):
    return out if type(out) is torch.Tensor else out.dequantize(dtype=torch.float32)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_without_stats_equals_with_stats(norm, fmt):
    """Omitting statistics preserves the output within the backend rounding tolerance."""
    if fmt == "mxfp8" and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    x, gamma, beta = make_inputs(norm, 256, 1024)
    out, mu, rsigma = norm_fwd(norm, x, gamma, beta, make_quantizer(fmt))
    out_n, mu_n, rsigma_n = norm_fwd(norm, x, gamma, beta, make_quantizer(fmt), with_stats=False)
    assert rsigma is not None and rsigma.shape == (256,)
    assert (mu is None) == (norm == "rmsnorm")
    assert mu_n is None and rsigma_n is None
    a, b = values(out), values(out_n)
    # The backend or rounding before MXFP8 quantization can vary with the statistics request.
    mismatch = (a != b).float().mean().item()
    assert mismatch < 5e-2, f"{mismatch:.2e} of the values differ without statistics"


@pytest.mark.parametrize("norm", NORMS)
def test_sm8x_mixed_forward(norm):
    """Exercise the single-CTA CuTeDSL path with a dtype combination unavailable in native CUDA."""
    if torch.cuda.get_device_capability() not in SM8X_NORM_CAPABILITIES or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL on compute capability 8.0, 8.6 or 8.9")
    x, gamma, beta = make_inputs(norm, 257, 128, dtype=torch.float32)
    gamma = gamma.bfloat16()
    if beta is not None:
        beta = beta.bfloat16()
    with cudnn_norm_fwd(False):
        out, mu, rsigma = norm_fwd(norm, x, gamma, beta, None, otype=tex.DType.kBFloat16)

    centered = x.double()
    if beta is not None:
        mean = centered.mean(dim=1)
        torch.testing.assert_close(mu, mean.float(), rtol=1e-5, atol=1e-6)
        centered = centered - mean[:, None]
    inv = (centered.square().mean(dim=1) + EPS).rsqrt()
    torch.testing.assert_close(rsigma, inv.float(), rtol=1e-5, atol=1e-6)
    expected = centered * inv[:, None] * gamma
    if beta is not None:
        expected = expected + beta
    torch.testing.assert_close(out, expected.bfloat16(), rtol=8e-3, atol=1e-5)


def test_sm8x_wide_layernorm_backward():
    """Wide FP32 rows exercise the direct-load layout and both gradient reduction kernels."""
    if torch.cuda.get_device_capability() not in SM8X_NORM_CAPABILITIES or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL on compute capability 8.0, 8.6 or 8.9")

    x, gamma, beta = make_inputs("layernorm", 256, 16384, dtype=torch.float32)
    gen = torch.Generator(device="cuda").manual_seed(4321)
    dz = torch.randn(x.shape, device=x.device, generator=gen)
    with cudnn_norm_fwd(False):
        _, mu, rsigma = norm_fwd("layernorm", x, gamma, beta, None)
        CORE_LIB.nvte_enable_cudnn_norm_bwd(False)
        dx, dgamma, dbeta = tex.layernorm_bwd(dz, x, mu, rsigma, gamma, 0, False)

    x_ref, gamma_ref, beta_ref = (t.double().requires_grad_() for t in (x, gamma, beta))
    y_ref = torch.nn.functional.layer_norm(x_ref, gamma.shape, gamma_ref, beta_ref, EPS)
    y_ref.backward(dz.double())
    for actual, expected in zip((dx, dgamma, dbeta), (x_ref.grad, gamma_ref.grad, beta_ref.grad)):
        torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=3e-5)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize(
    ("norm", "rows", "cols"), [("layernorm", 17, 90112), ("rmsnorm", 513, 65536)]
)
def test_wide_delayed_fp8(norm, rows, cols):
    """Check unrounded amax, quantization and stats on the wide vector and TMA paths."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("The wide delayed-scaling layouts require SM100 or SM103")
    if not cutedsl_enabled:
        pytest.skip("The wide delayed-scaling layouts require CuTeDSL")

    row = torch.full((cols,), 1024.0, device="cuda", dtype=torch.bfloat16)
    row[:8] = 1032.0
    x = row.repeat(rows, 1)
    gamma = torch.ones_like(row)
    beta = torch.zeros_like(row) if norm == "layernorm" else None
    ref = row.double()
    mean = ref.mean() if beta is not None else None
    if mean is not None:
        ref = ref - mean
    inverse = (ref.square().mean() + EPS).rsqrt()
    expected = ref * inverse
    scale = torch.full((1,), 3.25, device="cuda")
    amax = torch.zeros_like(scale)
    quantizer = Float8Quantizer(scale, amax, tex.DType.kFloat8E4M3, columnwise=False)
    expected_fp8 = (expected * scale).to(torch.float8_e4m3fn).view(torch.uint8)

    with cudnn_norm_fwd(False):
        for with_stats in (True, False):
            amax.zero_()
            out, mu, rsigma = norm_fwd(norm, x, gamma, beta, quantizer, with_stats=with_stats)
            assert torch.equal(out._data, expected_fp8.expand_as(out._data))
            torch.testing.assert_close(out._scale_inv, scale.reciprocal(), rtol=0, atol=0)
            torch.testing.assert_close(
                amax, expected.abs().amax().float().reshape_as(amax), rtol=3e-6, atol=1e-7
            )
            if with_stats:
                torch.testing.assert_close(
                    rsigma, inverse.float().expand_as(rsigma), rtol=3e-6, atol=0
                )
                if mean is not None:
                    torch.testing.assert_close(mu, mean.float().expand_as(mu), rtol=0, atol=0)
            else:
                assert mu is None and rsigma is None


class RecordedCalls:
    """Wrap tex.layernorm_fwd and tex.rmsnorm_fwd to record whether statistics were requested and
    returned."""

    def __init__(self, monkeypatch):
        self.calls = []
        self.input_dtypes = []
        # The namespaces that the modules and operations call them through (the number of
        # positional arguments with with_stats as the last one).
        targets = (
            ("transformer_engine.pytorch.cpp_extensions", "layernorm_fwd", 10),
            ("transformer_engine.pytorch.cpp_extensions", "rmsnorm_fwd", 9),
            ("transformer_engine.pytorch.ops.basic.layer_norm", "layernorm_fwd", 10),
            ("transformer_engine.pytorch.ops.basic.rmsnorm", "rmsnorm_fwd", 9),
        )
        for module_name, name, with_stats_position in targets:
            module = importlib.import_module(module_name)
            monkeypatch.setattr(
                module, name, self._wrap(getattr(module, name), with_stats_position)
            )

    def _wrap(self, original, with_stats_position):
        def wrapper(*args, **kwargs):
            self.input_dtypes.append(args[0].dtype)
            out = original(*args, **kwargs)
            requested = kwargs.get(
                "with_stats", args[-1] if len(args) == with_stats_position else True
            )
            self.calls.append((bool(requested), out[2] is not None))
            return out

        return wrapper


def make_module(kind, norm, hidden, out_features):
    dtype = torch.bfloat16
    if kind == "layernorm_linear":
        return te.LayerNormLinear(
            hidden, out_features, normalization=norm, params_dtype=dtype, device="cuda"
        )
    if kind == "layernorm_mlp":
        return te.LayerNormMLP(
            hidden, 2 * out_features, normalization=norm, params_dtype=dtype, device="cuda"
        )
    norm_op = (te.ops.LayerNorm if norm == "LayerNorm" else te.ops.RMSNorm)(
        hidden, dtype=dtype, device="cuda"
    )
    return te.ops.Sequential(
        norm_op, te.ops.Linear(hidden, out_features, dtype=dtype, device="cuda")
    )


@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("kind", ["standalone", "layernorm_linear", "layernorm_mlp"])
@pytest.mark.parametrize("amp", [False, True])
def test_fp32_residual_dtype(kind, norm, amp, monkeypatch):
    """Preserve the residual at the kernel boundary and use the activation dtype for outputs."""
    if not cutedsl_enabled:
        pytest.skip("Mixed normalization input and weight types require CuTeDSL forward")
    capability = torch.cuda.get_device_capability()
    if capability not in SM8X_NORM_CAPABILITIES and capability[0] not in (9, 10):
        pytest.skip("Mixed normalization backward requires a supported CuTeDSL kernel")
    hidden = 128
    param_dtype = torch.bfloat16
    output_dtype = torch.float16 if amp else param_dtype
    if kind == "standalone":
        module = getattr(te, norm)(hidden, dtype=param_dtype, device="cuda")
    else:
        cls = te.LayerNormLinear if kind == "layernorm_linear" else te.LayerNormMLP
        module = cls(
            hidden,
            256,
            normalization=norm,
            params_dtype=param_dtype,
            device="cuda",
            return_layernorm_output=True,
        )
    recorded = RecordedCalls(monkeypatch)
    x = torch.randn(32, hidden, dtype=torch.float32, device="cuda", requires_grad=True)
    with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
        result = module(x)
    outputs = result if isinstance(result, tuple) else (result,)
    assert len(outputs) == (1 if kind == "standalone" else 2)
    assert all(out.dtype == output_dtype for out in outputs)
    assert recorded.input_dtypes and all(dtype == x.dtype for dtype in recorded.input_dtypes)
    torch.autograd.backward(outputs, [torch.ones_like(out) for out in outputs])
    assert x.grad.dtype == x.dtype
    for param in module.parameters():
        assert param.grad.dtype == param.dtype


@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
def test_fp32_residual_autocast_odd_width(norm, monkeypatch):
    """Preserve the FP32 residual through normalization and its backward at width 129."""
    capability = torch.cuda.get_device_capability()
    if not cutedsl_enabled or (
        capability not in SM8X_NORM_CAPABILITIES
        and capability[0] not in (9, 10)
        and capability != (12, 0)
    ):
        pytest.skip("Requires CuTeDSL normalization forward and backward")

    module = getattr(te, norm)(129, dtype=torch.bfloat16, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(4321)
    x = torch.randn((37, 129), device="cuda", generator=gen, dtype=torch.float32)
    if norm == "LayerNorm":
        # Pair deviations around an exactly representable mean to stress the variance calculation.
        deviations = (x[:, :64] * 8192).round() / 8192
        x[:, :64] = 1024 + deviations
        x[:, 64:128] = 1024 - deviations
        x[:, -1] = 1024
    x.requires_grad_()
    x_ref = x.detach().double().requires_grad_()
    dz = torch.randn(x.shape, device=x.device, generator=gen, dtype=torch.float16)
    recorded = RecordedCalls(monkeypatch)
    with cudnn_norm_fwd(False):
        CORE_LIB.nvte_enable_cudnn_norm_bwd(False)
        with torch.autocast("cuda", dtype=torch.float16):
            y = module(x)
        y.backward(dz)

    centered = x_ref - x_ref.mean(dim=-1, keepdim=True) if norm == "LayerNorm" else x_ref
    y_ref = centered * (centered.square().mean(dim=-1, keepdim=True) + EPS).rsqrt()
    parameters = tuple(module.parameters())
    params_ref = [param.detach().double().requires_grad_() for param in parameters]
    y_ref = y_ref * params_ref[0]
    if norm == "LayerNorm":
        y_ref = y_ref + params_ref[1]
    y_ref.backward(dz.double())

    assert recorded.input_dtypes == [torch.float32]
    torch.testing.assert_close(y, y_ref.half(), rtol=1e-3, atol=3e-4)
    torch.testing.assert_close(x.grad, x_ref.grad.float(), rtol=2e-5, atol=3e-5)
    for param, ref in zip(parameters, params_ref):
        torch.testing.assert_close(param.grad, ref.grad.to(param.dtype), rtol=8e-3, atol=3e-4)


@pytest.mark.parametrize("kind", ["layernorm_linear", "layernorm_mlp", "ops"])
@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("fp8", [False, True])
def test_modules_request_statistics_only_for_backward(kind, norm, fp8, monkeypatch):
    """Modules request statistics when grad mode is enabled and omit them in no_grad."""
    if fp8 and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    hidden, rows, out_features = 1024, 256, 512
    model = make_module(kind, norm, hidden, out_features)
    fp8_recipe = recipe.MXFP8BlockScaling() if fp8 else None
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    recorded = RecordedCalls(monkeypatch)

    def forward(grad, requires_grad):
        recorded.calls.clear()
        inp = x.clone().requires_grad_(requires_grad)
        with torch.set_grad_enabled(grad), te.autocast(enabled=fp8, recipe=fp8_recipe):
            out = model(inp)
        out = out[0] if isinstance(out, tuple) else out
        torch.cuda.synchronize()
        return out.detach(), list(recorded.calls)

    out_no_grad, calls_no_grad = forward(False, False)
    out_grad, calls_grad = forward(True, True)
    assert calls_no_grad and all(call == (False, False) for call in calls_no_grad), calls_no_grad
    assert calls_grad and all(call == (True, True) for call in calls_grad), calls_grad
    # Backend-dependent MXFP8 rounding differences propagate through both MLP GEMMs.
    assert relative_error(out_no_grad, out_grad) < 5e-2
    if kind != "ops":
        _, calls_params = forward(True, False)
        assert all(call == (True, True) for call in calls_params), calls_params


@pytest.mark.parametrize(
    "cols,threshold", [(4352, 2048), (6144, 2048), (6656, 8192), (7168, 2048), (7296, 2048)]
)
def test_rubin_rmsnorm_bf16_varied_rows(cols, threshold):
    """Exercise both layouts, including an incomplete row pair, with one compiled width."""
    if torch.cuda.get_device_capability() != (10, 7) or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL normalization on SM107")
    x, gamma, _ = make_inputs("rmsnorm", threshold + 1, cols)
    expected_rsigma = torch.rsqrt(x.float().square().mean(dim=-1) + EPS)
    expected = x.float() * expected_rsigma[:, None] * gamma.float()
    with cudnn_norm_fwd(False):
        for rows in (threshold - 1, threshold, threshold + 1, threshold - 1):
            out, _, rsigma = norm_fwd("rmsnorm", x[:rows], gamma, None, None)
            torch.testing.assert_close(rsigma, expected_rsigma[:rows], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(out.float(), expected[:rows], rtol=0.008, atol=0.004)


def test_rubin_rmsnorm_current_fp8_varied_rows():
    """Reuse one compiled width on either side of the independent-row threshold."""
    if torch.cuda.get_device_capability() != (10, 7) or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL normalization on SM107")
    with cudnn_norm_fwd(False):
        for rows in (4094, 4097, 4094):
            x, gamma, _ = make_inputs("rmsnorm", rows, 512)
            expected_rsigma = torch.rsqrt(x.float().square().mean(dim=-1) + EPS)
            expected = x.float() * expected_rsigma[:, None] * gamma.float()
            out, _, rsigma = norm_fwd("rmsnorm", x, gamma, None, make_quantizer("fp8_current_row"))
            torch.testing.assert_close(rsigma, expected_rsigma, rtol=1e-5, atol=1e-6)
            assert relative_error(out.dequantize(dtype=torch.float32), expected) < 0.035


@pytest.mark.parametrize("cols", [4096, 7168])
def test_rubin_rmsnorm_mxfp8_varied_rows(cols):
    """Reuse one compiled width across the shared-gamma cutoff and compare exact MXFP8 bytes."""
    if torch.cuda.get_device_capability() != (10, 7) or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL normalization on SM107")
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    quantizer.optimize_for_gemm = True
    x = alternating_unit_input(16512, cols, torch.bfloat16)
    gamma = torch.linspace(0.5, 1.7, cols, device="cuda", dtype=x.dtype)
    with cudnn_norm_fwd(False):
        for rows in (16384, 16512, 16384):
            out, _, rsigma = norm_fwd("rmsnorm", x[:rows], gamma, None, quantizer, eps=0.0)
            torch.testing.assert_close(rsigma, torch.ones_like(rsigma), rtol=0, atol=0)
            assert_quantized_buffers_equal(out, quantizer(x[:rows] * gamma))


@pytest.mark.parametrize(
    "norm,cols,rows,rowwise,colwise,margin",
    [
        ("layernorm", 7168, 4096, True, False, 0),
        ("rmsnorm", 4096, 8192, True, False, 12),
        ("rmsnorm", 4096, 4096, True, True, 0),
        ("rmsnorm", 4096, 4096, False, True, 0),
    ],
)
def test_rubin_mxfp8_interleaved_rows(norm, cols, rows, rowwise, colwise, margin):
    """Reuse one width across complete swizzle groups, padding and a partial row pair."""
    if torch.cuda.get_device_capability() != (10, 7) or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL normalization on SM107")
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=colwise)
    quantizer.optimize_for_gemm = True
    delta = 32 if colwise else 1
    # Opposite signs give exact zero means. Powers of two give exact inverse RMS
    # while varying both the saved statistics and the payload across rows.
    signs = torch.randint(2, (rows + delta, cols // 2), dtype=torch.int8, device="cuda") * 2 - 1
    units = torch.stack((signs, -signs), dim=-1).flatten(1).bfloat16()
    scale = torch.exp2(torch.arange(rows + delta, device="cuda", dtype=torch.float32) % 3)
    x = units * scale.bfloat16()[:, None]
    gamma = torch.linspace(0.5, 1.7, cols, device="cuda", dtype=x.dtype)
    beta = torch.zeros_like(gamma) if norm == "layernorm" else None
    with cudnn_norm_fwd(False):
        for m in (rows - delta, rows, rows + delta, rows):
            out, mu, rsigma = norm_fwd(
                norm, x[:m], gamma, beta, quantizer, eps=0.0, sm_margin=margin
            )
            if norm == "layernorm":
                torch.testing.assert_close(mu, torch.zeros_like(mu), rtol=0, atol=0)
            torch.testing.assert_close(rsigma, scale[:m].reciprocal(), rtol=0, atol=0)
            assert_quantized_buffers_equal(out, quantizer(units[:m] * gamma))


@contextlib.contextmanager
def allow_cutedsl_fallback(expected):
    """Exercise a known fallback when the strict CuTeDSL diagnostic would stop dispatch."""
    disable = (
        expected
        and cutedsl_enabled
        and os.getenv("NVTE_REPORT_IF_CUTEDSL_BACKEND_NOT_CHOSEN") == "ERROR"
    )
    if disable:
        CORE_LIB.nvte_set_cutedsl_backend(0)
    try:
        yield
    finally:
        if disable:
            CORE_LIB.nvte_set_cutedsl_backend(1)


@contextlib.contextmanager
def cudnn_norm_fwd(enabled):
    """Force (or disable) the cuDNN forward normalization."""
    CORE_LIB.nvte_enable_cudnn_norm_fwd(bool(enabled))
    try:
        yield
    finally:
        CORE_LIB.nvte_reset_cudnn_norm_selection()


def make_frozen_model(kind, norm, hidden, out_features, ln_weight_requires_grad):
    """Normalization + Linear whose weight is frozen: the fused module or the operation fuser."""
    torch.manual_seed(1234)
    dtype = torch.bfloat16
    if kind == "module":
        model = te.LayerNormLinear(
            hidden, out_features, bias=False, normalization=norm, params_dtype=dtype, device="cuda"
        )
        model.weight.requires_grad_(False)
        model.layer_norm_weight.requires_grad_(ln_weight_requires_grad)
        if norm == "LayerNorm":
            model.layer_norm_bias.requires_grad_(ln_weight_requires_grad)
        return model
    norm_op = (te.ops.LayerNorm if norm == "LayerNorm" else te.ops.RMSNorm)(
        hidden, dtype=dtype, device="cuda"
    )
    linear = te.ops.Linear(hidden, out_features, bias=False, dtype=dtype, device="cuda")
    linear.weight.requires_grad_(False)
    for param in norm_op.parameters():
        param.requires_grad_(ln_weight_requires_grad)
    return te.ops.Sequential(norm_op, linear)


def input_gradient(model, x, dy, fp8_recipe):
    # Poison cached statistics buffers so stale values cannot hide a missing write.
    blocks = [torch.full((x.shape[0],), float("nan"), device="cuda") for _ in range(4)]
    del blocks
    x = x.detach().clone().requires_grad_(True)
    with te.autocast(enabled=True, recipe=fp8_recipe):
        y = model(x)
    y.backward(dy)
    torch.cuda.synchronize()
    return y.detach(), x.grad.detach()


def relative_error(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("kind", ["module", "ops"])
@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("ln_weight_requires_grad", [False, True])
def test_frozen_weight_input_gradient(kind, norm, ln_weight_requires_grad):
    """Freezing the Linear weight lets its input quantizer omit column-wise data.
    The input gradient still requires the forward normalization statistics."""
    rows, hidden, out_features = 256, 1024, 512
    fp8_recipe = recipe.MXFP8BlockScaling()
    model = make_frozen_model(kind, norm, hidden, out_features, ln_weight_requires_grad)
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    dy = torch.randn(rows, out_features, device="cuda", dtype=torch.bfloat16, generator=gen)

    with cudnn_norm_fwd(False):
        y_ref, dx_ref = input_gradient(model, x, dy, fp8_recipe)
    with cudnn_norm_fwd(True):
        y, dx = input_gradient(model, x, dy, fp8_recipe)

    assert torch.isfinite(dx).all(), "non-finite input gradient"
    # Allow for differences in affine rounding before quantization.
    assert relative_error(y, y_ref) < 3e-2
    assert (
        relative_error(dx, dx_ref) < 5e-2
    ), f"input gradient differs: {relative_error(dx, dx_ref)}"


@pytest.mark.parametrize("norm, add", [("layernorm", False), ("rmsnorm", False), ("rmsnorm", True)])
def test_graph_capture_of_first_call(norm, add):
    """The first call of a backward configuration (kernel compilation and workspace query) inside
    CUDA graph capture; replays match eager calls, also after the inputs change."""
    rows, cols = 3000, 3328  # a hidden size that no other test uses
    x, gamma, beta = make_inputs(norm, rows, cols)
    _, mu, rsigma = norm_fwd(norm, x, gamma, beta, None)  # the forward is not under test here
    dz = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    addend = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) if add else None

    def call():
        if norm == "layernorm":
            return tex.layernorm_bwd(dz, x, mu, rsigma, gamma, 0, False)
        if add:
            return tex.rmsnorm_bwd_add(dz, x, addend, rsigma, gamma, 0, False)
        return tex.rmsnorm_bwd(dz, x, rsigma, gamma, 0, False)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = call()
    torch.cuda.current_stream().wait_stream(stream)
    for scale in (1.0, 0.5):
        dz.mul_(scale)
        for t in out:
            t.fill_(float("nan"))
        graph.replay()
        expected = call()
        torch.cuda.synchronize()
        for replayed, eager in zip(out, expected):
            assert torch.isfinite(replayed).all()
            assert torch.equal(replayed, eager)


@pytest.mark.parametrize(
    "sm_arch, cols, cluster, required",
    [
        (108, 49152, 2, 197016),
        (108, 65536, 4, 131480),
        (100, 44032, 2, 197016),
        (103, 51200, 2, 229784),
        (100, 62464, 4, 131480),
        (103, 66560, 4, 164248),
    ],
)
def test_wide_rmsnorm_backward_layout(monkeypatch, sm_arch, cols, cluster, required):
    """A wide RMSNorm tile must fit the current device, including reduction scratch."""
    bwd = pytest.importorskip("transformer_engine.common.CuTeDSL.normalization.norm_bwd")
    cfg = bwd.NormBwdConfig("rmsnorm", "BFloat16", "BFloat16", False, False, cols)
    monkeypatch.setattr(bwd, "_device_cluster_limit", lambda: 8)
    for limit in (required, required + 1):
        kernel = bwd.NormBwdKernel(cfg, smem_limit=limit, sm_arch=sm_arch)
        assert (kernel.WN, kernel.K, kernel.STAGES) == (16, cluster, 2)
        assert kernel.SMEM_BYTES == required
    for arch, limit in ((sm_arch, required - 1), (120, 99 * 1024)):
        kernel = bwd.NormBwdKernel(cfg, smem_limit=limit, sm_arch=arch)
        assert kernel.SMEM_BYTES <= limit
        assert (kernel.WN, kernel.K, kernel.STAGES) != (16, cluster, 2)

    unaligned = bwd.NormBwdConfig("rmsnorm", "BFloat16", "BFloat16", False, False, cols, align=4)
    assert not bwd.NormBwdKernel(unaligned, sm_arch=sm_arch).PIPELINE
    monkeypatch.setattr(bwd, "_device_cluster_limit", lambda: cluster - 1)
    if cols == 51200:
        # A single CTA cannot cover this width in the direct layout.
        with pytest.raises(ValueError, match="too large"):
            bwd.NormBwdKernel(cfg, sm_arch=sm_arch)
    else:
        assert bwd.NormBwdKernel(cfg, sm_arch=sm_arch).K < cluster


def test_wide_rmsnorm_backward_partial_columns(monkeypatch):
    """Partial 128-column tiles use the generic layout above six iterations per thread."""
    bwd = pytest.importorskip("transformer_engine.common.CuTeDSL.normalization.norm_bwd")
    monkeypatch.setattr(bwd, "_device_cluster_limit", lambda: 8)

    def layout(cols):
        cfg = bwd.NormBwdConfig("rmsnorm", "BFloat16", "BFloat16", False, False, cols)
        kernel = bwd.NormBwdKernel(cfg, sm_arch=103)
        return kernel.WN, kernel.K, kernel.STAGES

    assert layout(49144) == layout(51072) == (16, 2, 2)
    assert layout(51192) != (16, 2, 2)


def test_rmsnorm_backward_without_clusters(monkeypatch):
    """Missing cluster support disables the pipeline and multi-CTA layouts."""
    bwd = pytest.importorskip("transformer_engine.common.CuTeDSL.normalization.norm_bwd")
    monkeypatch.setattr(bwd, "_device_cluster_limit", lambda: 1)
    cfg = bwd.NormBwdConfig("rmsnorm", "Float16", "Float16", False, False, 49152)
    kernel = bwd.NormBwdKernel(cfg, sm_arch=108)
    assert kernel.K == 1 and not kernel.CLUSTER_LAUNCH and not kernel.PIPELINE
    cfg = bwd.NormBwdConfig("rmsnorm", "Float16", "Float16", False, False, 65536)
    with pytest.raises(ValueError, match="too large"):
        bwd.NormBwdKernel(cfg, sm_arch=108)


def graph_kernel_params(graph):
    """Return the launch parameters of the kernels captured in a CUDA graph."""
    from cuda.bindings import driver  # pylint: disable=import-outside-toplevel

    handle = driver.CUgraph(graph.raw_cuda_graph())
    status, _, count = driver.cuGraphGetNodes(handle)
    assert status == driver.CUresult.CUDA_SUCCESS
    status, nodes, _ = driver.cuGraphGetNodes(handle, count)
    assert status == driver.CUresult.CUDA_SUCCESS
    kernels = []
    for node in nodes:
        status, node_type = driver.cuGraphNodeGetType(node)
        assert status == driver.CUresult.CUDA_SUCCESS
        if node_type == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            status, params = driver.cuGraphKernelNodeGetParams(node)
            assert status == driver.CUresult.CUDA_SUCCESS
            kernels.append(params)
    return kernels


@pytest.mark.parametrize(
    "rows, cols, swizzled",
    [
        (384, 8192, False),
        (511, 7168, True),
        (512, 7168, False),
        (2048, 6144, False),
        (2048, 7168, False),
    ],
)
def test_rubin_dual_mxfp8_rmsnorm(rows, cols, swizzled, monkeypatch):
    """Automatic dispatch uses one clustered kernel for both MXFP8 directions."""
    if torch.cuda.get_device_capability() != (10, 7) or not cutedsl_enabled:
        pytest.skip("Requires CuTeDSL normalization on SM107")
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("Inspecting caller graph nodes requires raw CUDA graph access")
    x, gamma, _ = make_inputs("rmsnorm", rows, cols)
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3)
    quantizer.optimize_for_gemm = swizzled

    def forward():
        return tex.rmsnorm_fwd(x, gamma, EPS, None, quantizer, tex.DType.kBFloat16, 0, False)

    try:
        with monkeypatch.context() as environment:
            environment.delenv("NVTE_NORM_FWD_USE_CUDNN", raising=False)
            CORE_LIB.nvte_reset_cudnn_norm_selection()
            eager, _, _ = forward()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                out, _, rsigma = forward()
            graph.replay()
    finally:
        CORE_LIB.nvte_reset_cudnn_norm_selection()

    grids = [(p.gridDimX, p.gridDimY) for p in graph_kernel_params(graph)]
    assert grids == [((rows + 31) // 32, cols // 1024)]
    assert_quantized_buffers_equal(out, eager)
    torch.testing.assert_close(
        rsigma, (x.float().square().mean(1) + EPS).rsqrt(), rtol=1e-5, atol=0
    )


@pytest.mark.parametrize(
    "rows, cols, margin, grid_x, grid_y",
    [
        (7, 131080, 0, 24, 8),
        (8, 131080, 0, 8, 17),
        (257, 90112, 0, None, 6),
        (512, 49152, 1, None, 3),
        (512, 49152, 64, None, 3),
    ],
    ids=["split", "two_grid", "resident", "resident_cap", "sm_budget"],
)
def test_wide_bf16_layernorm_backward(rows, cols, margin, grid_x, grid_y, monkeypatch):
    """The default wide LayerNorm route uses the intended grid and computes all gradients."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) not in ((10, 0), (10, 3)) or not cutedsl_enabled:
        pytest.skip("Wide CuTeDSL backward requires SM100 or SM103")
    if grid_x is None:
        sms = props.multi_processor_count
        if margin >= sms:
            pytest.skip("SM margin must leave at least one SM")
        resident = {3: 46, 6: 23}[grid_y] * sms // 152
        grid_x = max(1, min(resident, (sms - margin) // grid_y))
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("Inspecting caller graph nodes requires raw CUDA graph access")

    x, gamma, _ = make_inputs("layernorm", rows, cols)
    dz = torch.randn_like(x)
    x64, dz64 = x.double(), dz.double()
    mean = x64.mean(dim=1)
    rsigma = ((x64 - mean[:, None]).square().mean(dim=1) + EPS).rsqrt().float()
    mu = mean.float()
    y = (x64 - mu[:, None]) * rsigma[:, None]
    dy = dz64 * gamma
    expected_dx = dy - dy.mean(dim=1, keepdim=True) - y * (dy * y).mean(dim=1, keepdim=True)
    expected = (expected_dx * rsigma[:, None], (dz64 * y).sum(dim=0), dz64.sum(dim=0))

    def backward():
        return tex.layernorm_bwd(dz, x, mu, rsigma, gamma, margin, False)

    try:
        with monkeypatch.context() as environment:
            environment.delenv("NVTE_NORM_BWD_USE_CUDNN", raising=False)
            CORE_LIB.nvte_reset_cudnn_norm_selection()
            actual = backward()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                captured = backward()
    finally:
        CORE_LIB.nvte_reset_cudnn_norm_selection()

    for grad, ref in zip(actual, expected):
        torch.testing.assert_close(grad, ref.to(grad.dtype), atol=0.002, rtol=0.008)
    assert all(grad.shape == ref.shape for grad, ref in zip(captured, expected))
    grids = [(p.gridDimX, p.gridDimY) for p in graph_kernel_params(graph)]
    assert (grid_x, grid_y) in grids


@pytest.mark.skipif(
    torch.cuda.get_device_capability() >= (10, 0),
    reason="MXFP8 and NVFP4 output are supported from compute capability 10.0 on",
)
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4", "nvfp4_rht"])
def test_unsupported_arch_raises(norm, fmt):
    """Before compute capability 10.0, MXFP8 and NVFP4 output raise an error that Python catches,
    from the normalization and from the quantizer on its own (the unfused path)."""
    x, gamma, beta = make_inputs(norm, 128, 1024)

    name = "nvfp4_rowcol" if fmt == "nvfp4" else fmt
    error = f"{fmt[:5].upper()} (output|quantization) is not supported on compute capability"
    with pytest.raises(RuntimeError, match=error):
        norm_fwd(norm, x, gamma, beta, make_quantizer(name))
    with pytest.raises(RuntimeError, match=error):
        make_quantizer(name)(x)
        torch.cuda.synchronize()


@pytest.mark.parametrize("arch", [100, 103, 107])
def test_swizzled_mxfp8_rmsnorm_forward_layout(arch):
    """Check the row-pair threshold and persistent grid for swizzled row-wise scales."""
    fwd = pytest.importorskip("transformer_engine.common.CuTeDSL.normalization.norm_fwd")

    def kernel(
        cols, *, row_loop=False, swizzled=True, norm="rmsnorm", otype="Float8E4M3", colwise=False
    ):
        cfg = fwd.NormFwdConfig(
            norm,
            "BFloat16",
            "BFloat16",
            otype,
            "mxfp8",
            rowwise=True,
            colwise=colwise,
            swizzled=swizzled,
            with_amax=False,
            zero_centered_gamma=False,
            gamma_in_weight_dtype=False,
            cols=cols,
            row_loop=row_loop,
        )
        return fwd.NormFwdKernel(cfg, arch)

    blackwell = arch in (100, 103)
    assert kernel(7168, row_loop=True).TUNE_PERSISTENT_GRID == blackwell
    assert not kernel(7168, row_loop=True, norm="layernorm").TUNE_PERSISTENT_GRID
    assert not kernel(7168, row_loop=True, otype="Float8E5M2").TUNE_PERSISTENT_GRID
    assert kernel(7168, swizzled=False).SMALL_N is None
    assert kernel(7168, swizzled=False).INTERLEAVE_TILES == 0
    assert kernel(7168, otype="Float8E5M2").INTERLEAVE_TILES == 0
    assert kernel(7168, colwise=True, norm="layernorm").INTERLEAVE_TILES == 0
    assert kernel(7168, colwise=True).INTERLEAVE_TILES == (0 if blackwell else 32)
    assert kernel(7168, row_loop=True).INTERLEAVE_TILES == (0 if blackwell else 32)
    assert kernel(7168).SMALL_N.INTERLEAVE_TILES == (0 if blackwell else 64)
    if not blackwell:
        assert kernel(7168).SMALL_N_MIN_ROWS == 8192
        return
    for cols in (7168, 7200):
        layout = kernel(cols)
        pair = layout.SMALL_N
        assert layout.SMALL_N_MIN_ROWS == 5120
        assert (pair.TR, pair.RPT, pair.W) == (1, 2, layout.W)
    for cols in (4096, 4480, 7040):
        assert kernel(cols).SMALL_N is None


@pytest.mark.parametrize("kind", ["bf16", "fp8_current_row"])
def test_persistent_rmsnorm_fwd_graph(kind):
    """A private occupancy probe preserves positive-margin outputs under caller capture."""
    arch = torch.cuda.get_device_capability()
    if (
        not (arch in ((10, 0), (10, 3)) or (arch == (10, 7) and kind == "bf16"))
        or not cutedsl_enabled
    ):
        pytest.skip("This CuTeDSL layout requires persistent-grid tuning")
    if kind == "fp8_current_row" and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    x, gamma, _ = make_inputs("rmsnorm", 2048, 5120)
    quantizer = make_quantizer(kind)

    def forward():
        return tex.rmsnorm_fwd(x, gamma, EPS, None, quantizer, tex.DType.kBFloat16, 1, False, True)

    with cudnn_norm_fwd(False):
        eager, _, eager_rsigma = forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, _, captured_rsigma = forward()
        graph.replay()
        torch.cuda.synchronize()

    torch.testing.assert_close(values(captured), values(eager), rtol=0, atol=0)
    torch.testing.assert_close(captured_rsigma, eager_rsigma, rtol=0, atol=0)
    for name in BUFFERS:
        eager_buf = getattr(eager, name, None)
        if eager_buf is not None:
            torch.testing.assert_close(getattr(captured, name), eager_buf, rtol=0, atol=0)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize(
    "mixed_input,margin,short_grid",
    [(False, 0, False), (False, 64, False), (True, 0, False), (False, 0, True)],
    ids=["bf16", "bf16_margin", "fp32_to_bf16", "bf16_short_grid"],
)
def test_bf16_forward_partial_row_block_graph(norm, mixed_input, margin, short_grid):
    """Check single-launch row tails and the warp layout on either side of its cutoff."""
    arch = torch.cuda.get_device_capability()
    supported = arch == (10, 7) or (arch in ((10, 0), (10, 3)) and not (mixed_input or short_grid))
    if not supported or not cutedsl_enabled:
        pytest.skip("This CuTeDSL forward layout is unavailable")
    if margin >= torch.cuda.get_device_properties("cuda").multi_processor_count:
        pytest.skip("The SM margin must leave at least one SM available")
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("Inspecting caller graph nodes requires raw CUDA graph access")

    if mixed_input or short_grid:
        sm_count = torch.cuda.get_device_properties("cuda").multi_processor_count
        cutoff = (8 if mixed_input else 2) * sm_count
        row_counts = (cutoff - 1, cutoff, cutoff + 1)
        cols = 8192
    else:
        row_counts = (4095, 4096, 4097, 4099)
        cols = 512
    dtype = torch.float32 if mixed_input else torch.bfloat16
    x, gamma, beta = make_inputs(norm, max(row_counts), cols, dtype=dtype)
    gamma = gamma.bfloat16()
    if beta is not None:
        beta = beta.bfloat16()

    def forward(rows):
        args = (EPS, None, None, tex.DType.kBFloat16, margin, False)
        if norm == "layernorm":
            return tex.layernorm_fwd(x[:rows], gamma, beta, *args)
        return tex.rmsnorm_fwd(x[:rows], gamma, *args)

    with cudnn_norm_fwd(False):
        for rows in row_counts:
            forward(rows)  # Compile and load the kernel before inspecting the caller graph.
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                output = forward(rows)
            graph.replay()
            assert output[0].shape == (rows, cols)
            last = x[rows - 1].double()
            if beta is not None:
                last = last - last.mean()
            expected = last * (last.square().mean() + EPS).rsqrt() * gamma
            if beta is not None:
                expected = expected + beta
            torch.testing.assert_close(output[0][-1], expected.bfloat16(), atol=2e-3, rtol=8e-3)
            kernels = graph_kernel_params(graph)
            assert (
                len(kernels) == 1
            ), f"{norm} with {rows} rows captured {len(kernels)} kernel launches"
            if mixed_input or margin or short_grid:
                eight_warps = (mixed_input and rows >= cutoff) or (short_grid and rows <= cutoff)
                assert kernels[0].blockDimX == (256 if eight_warps else 128)
