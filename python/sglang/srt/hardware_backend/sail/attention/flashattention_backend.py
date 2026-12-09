from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.flash_attention import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMultiStepBackend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def resolve_sail_sm89_decode_num_splits(
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    num_sms: int,
) -> int:
    """Choose a power-of-two SplitKV factor for SAIL FA3 decode on SM89+ PPUs.

    SAIL FA3's built-in ``num_splits=0`` heuristic under-splits medium-batch
    GQA decode on 39-SM PPUs (ZW-M890P). Targeting ~6.5 SM waves for
    ``head_dim < 256`` and ~13 SM waves for ``head_dim >= 256`` (where each
    CTA processes fewer KV tokens per tile) keeps all SMs busy while avoiding
    combine overhead on very small or very large batches.

    Returns ``0`` outside the tuned concurrency window to delegate to FA3's
    runtime heuristic.
    """
    if batch_size <= 0 or num_kv_heads <= 0 or head_dim <= 0 or num_sms <= 0:
        return 0
    eff_heads = batch_size * num_kv_heads
    if head_dim >= 256:
        # Let FA3 pick >32 splits for tiny eff_heads (e.g. B=1, kv=2 at 8K-32K).
        if eff_heads <= 4:
            return 0
        target_ctas = 13 * num_sms
        max_splits = 32
    else:
        target_ctas = (13 * num_sms) // 2
        if eff_heads <= 8 or eff_heads > target_ctas + (target_ctas // 4):
            return 0
        max_splits = 16
    if eff_heads > target_ctas + (target_ctas // 4):
        return 0
    ratio = target_ctas / eff_heads
    if ratio <= 1.0:
        return 1
    exp = int(math.floor(math.log2(ratio) + 0.5))
    return max(1, min(max_splits, 1 << exp))


class SailFlashAttentionBackend(FlashAttentionBackend):
    """FlashAttention backend running on the SAIL FA3 build."""

    def _init_flash_attention_functions(self, device_capability):
        if self.fa_impl_ver != 3:
            raise NotImplementedError(
                f"FA{self.fa_impl_ver} is not supported on SAIL; use fa3."
            )
        if self.fa3_upgrades_to_fa4:
            raise NotImplementedError("FA4 layers are not supported on SAIL.")
        self._fa_kernels = {3: (flash_attn_varlen_func, flash_attn_with_kvcache)}
        self._get_scheduler_metadata = get_scheduler_metadata
        self._get_fa_runtime_policy = None
        if device_capability >= (8, 9):
            self._sail_sm89_num_sms = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
        else:
            self._sail_sm89_num_sms = 0

    def _resolve_decode_num_splits(
        self, batch_size: int, num_kv_heads: int, head_dim: int
    ) -> int:
        if (
            self.decode_num_splits != 0
            or self._sail_sm89_num_sms <= 0
            or not envs.SGLANG_OPT_SAIL_FA3_DECODE_NUM_SPLITS.get()
        ):
            return self.decode_num_splits
        return resolve_sail_sm89_decode_num_splits(
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_sms=self._sail_sm89_num_sms,
        )


class SailFlashAttentionMultiStepBackend(FlashAttentionMultiStepBackend):
    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        fa_impl_ver: int = 3,
    ):
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.runner_ids = model_runner.runner_ids
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                SailFlashAttentionBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    fa_impl_ver=fa_impl_ver,
                )
            )
        self.attn_backend_list = self.attn_backends
        self.forward_metadata = None
