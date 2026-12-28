"""Seam-B in vLLM without editing site-packages: a runtime patch of
`vllm.models.ergo.amd.model.ErgoDecoderLayer.forward`, installed by
`seam/site/sitecustomize.py` when `ERGO_SEAM_B=1`.

On a FULL CUDA-graph step of `ERGO_SEAM_MIN_ROWS..256` rows (the same answer on
every rank), a MoE layer the monokernel does not serve runs its attention core
without `wo`, then one Seam-B launch (O proj + all-reduce + post-attention norm,
residual mix, ffn_norm), then the stock MoE and FFN boundary. Every other step
keeps the stock path."""

import os
from types import SimpleNamespace

import torch

MIN_ROWS = int(os.environ.get("ERGO_SEAM_MIN_ROWS", "27"))
MAX_ROWS = 256
_seam = None  # the SeamB (one peer buffer for every layer and model)
_stats = {"served": 0, "refused": 0}


def _log(msg):
    from vllm.logger import init_logger

    init_logger("vllm.seam").info(msg)


def _get_seam(device):
    global _seam
    if _seam is None:
        from vllm.distributed import get_tp_group

        from seam.seam_b import SeamB

        tp = get_tp_group()
        _seam = SeamB(tp.cpu_group, tp.rank_in_group, device)
        _log(f"Ergo Seam-B: peer buffer ready, rows {MIN_ROWS}..{MAX_ROWS}")
    return _seam


def _weights(layer):
    """The layer's Seam-B weights, prepared once (eagerly, before captures)."""
    w = getattr(layer, "_seam_w", None)
    if w is None:
        from vllm.models.ergo.amd.moe import ErgoMoE

        wo = layer.attention.wo.weight
        ok = (
            isinstance(layer.feed_forward, ErgoMoE)
            and wo.dtype == torch.bfloat16
            and tuple(wo.shape) == (8192, 1024)
            and layer.attention.wo.tp_size == 8
            and layer.post_attention_norm.variance_epsilon == 1e-12
        )
        w = False
        if ok:
            w = SimpleNamespace(
                wo=wo.data.contiguous(),
                post_attention_norm=layer.post_attention_norm.weight.data.float().contiguous(),
                branch_coef=layer.post_attention_residual.branch_coefficient.data.float().contiguous(),
                residual_coef=layer.post_attention_residual.residual_coefficient.data.float().contiguous(),
                ffn_norm=layer.ffn_norm.weight.data.float().contiguous(),
            )
            seam = _get_seam(wo.device)
            seam._wa(w), seam._wo(w)  # cache the derived weights now
        layer._seam_w = w
    return w


def _serves(rows):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return (
        MIN_ROWS <= rows <= MAX_ROWS
        and is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


def install():
    from vllm.models.ergo.amd import model as m

    Layer, Model = m.ErgoDecoderLayer, m.ErgoModel
    if getattr(Layer, "_seam_installed", False):
        return
    stock_forward = Layer.forward
    stock_model_forward = Model.forward

    def model_forward(self, *args, **kwargs):
        # first (eager, profile) call: the peer buffer and every layer's weights
        if not getattr(self, "_seam_ready", False):
            if not torch.cuda.is_current_stream_capturing():
                n = sum(bool(_weights(layer)) for layer in self.layers)
                _log(f"Ergo Seam-B: {n} of {len(self.layers)} layers prepared")
                self._seam_ready = True
        return stock_model_forward(self, *args, **kwargs)

    def forward(self, positions, residual, attention_input, next_norm,
                next_input=None, step=m.NOT_SHARDED):
        rows = positions.shape[0]
        w = getattr(self, "_seam_w", None)
        if (
            w
            and not step.sharded
            and _serves(rows)
            and residual.dtype == torch.float32
            and residual.is_contiguous()
        ):
            if self.mono is not None:
                out = self.mono(self, positions, residual, attention_input)
                if out is not None:
                    return out
            core = self.attention.core(positions, attention_input).reshape(rows, -1)
            residual, ffn_input = _seam(core.contiguous(), residual, w)
            _stats["served"] += 1
            if _stats["served"] == 1:
                _log(f"Ergo Seam-B: serving {rows} rows (layer {self.layer_id})")
            return _after_norm(self, residual, ffn_input, next_norm, next_input, step)
        return stock_forward(self, positions, residual, attention_input, next_norm,
                             next_input, step)

    def _after_norm(self, residual, ffn_input, next_norm, next_input, step):
        """`ErgoDecoderLayer._after_attention` from the FFN on (MoE layers)."""
        ffn_output, shared = self.feed_forward(ffn_input, False, fused_ep=step.fused_ep)
        shared_scale = self.feed_forward.shared_expert_output_norm.scale
        return (self.ffn_boundary or m.residual_norm)(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
            next_input=next_input,
        )

    Layer.forward = forward
    Model.forward = model_forward
    Layer._seam_installed = True
