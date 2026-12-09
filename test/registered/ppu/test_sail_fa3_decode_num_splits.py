import unittest

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
    SailFlashAttentionBackend,
    resolve_sail_sm89_decode_num_splits,
)
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


class TestSailFa3DecodeNumSplitsPolicy(unittest.TestCase):
    def test_sm89_39sm_wave_targeting(self):
        # head_dim=128 (~253 target CTAs on 39 SMs)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(1, 4, 128, 39), 0)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(4, 4, 128, 39), 16)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(8, 4, 128, 39), 8)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(16, 4, 128, 39), 4)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(32, 4, 128, 39), 2)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(32, 8, 128, 39), 1)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(64, 8, 128, 39), 0)

        # head_dim=256 (~507 target CTAs on 39 SMs)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(1, 2, 256, 39), 0)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(4, 2, 256, 39), 32)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(8, 2, 256, 39), 32)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(16, 2, 256, 39), 16)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(32, 2, 256, 39), 8)
        self.assertEqual(resolve_sail_sm89_decode_num_splits(0, 2, 256, 39), 0)

    def test_backend_respects_deterministic_and_kill_switch(self):
        backend = SailFlashAttentionBackend.__new__(SailFlashAttentionBackend)
        backend._sail_sm89_num_sms = 39

        # Deterministic mode (decode_num_splits=1) must not be overridden
        backend.decode_num_splits = 1
        self.assertEqual(backend._resolve_decode_num_splits(8, 4, 128), 1)

        # Kill switch disables heuristic
        backend.decode_num_splits = 0
        with envs.SGLANG_OPT_SAIL_FA3_DECODE_NUM_SPLITS.override(False):
            self.assertEqual(backend._resolve_decode_num_splits(8, 4, 128), 0)

        # Enabled on SM89+
        with envs.SGLANG_OPT_SAIL_FA3_DECODE_NUM_SPLITS.override(True):
            self.assertEqual(backend._resolve_decode_num_splits(8, 4, 128), 8)

        # Disabled on SM<89 (num_sms cached as 0)
        backend._sail_sm89_num_sms = 0
        self.assertEqual(backend._resolve_decode_num_splits(8, 4, 128), 0)


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() >= 89,
    "Requires Sail/PPU SM89+ device",
)
class TestSailFa3DecodeNumSplitsNumerical(unittest.TestCase):
    def test_tuned_splits_match_auto_and_cuda_graph_safe(self):
        from sglang.srt.hardware_backend.sail.attention.flash_attention import (
            flash_attn_with_kvcache,
            get_scheduler_metadata,
        )

        num_sms = torch.cuda.get_device_properties(0).multi_processor_count
        page_size = 64
        torch.manual_seed(0)

        for kv_heads, q_heads, head_dim, batch_size, seqlen in [
            (2, 16, 256, 8, 2048),
            (2, 16, 256, 16, 4096),
            (4, 32, 128, 16, 2048),
            (8, 64, 128, 8, 4096),
        ]:
            sp = resolve_sail_sm89_decode_num_splits(
                batch_size, kv_heads, head_dim, num_sms
            )
            self.assertGreater(sp, 0)
            npages = (seqlen + page_size - 1) // page_size
            tot_pages = batch_size * npages
            q = (
                torch.randn(
                    (batch_size, 1, q_heads, head_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.1
            )
            k_cache = (
                torch.randn(
                    (tot_pages, page_size, kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.1
            )
            v_cache = (
                torch.randn(
                    (tot_pages, page_size, kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.1
            )
            pt = torch.arange(tot_pages, dtype=torch.int32, device="cuda").view(
                batch_size, npages
            )
            seqlens = torch.full(
                (batch_size,), seqlen, dtype=torch.int32, device="cuda"
            )
            scale = head_dim**-0.5

            sm0 = get_scheduler_metadata(
                batch_size,
                1,
                seqlen,
                q_heads,
                kv_heads,
                head_dim,
                seqlens,
                torch.bfloat16,
                page_size=page_size,
                causal=True,
                num_splits=0,
            )
            sm1 = get_scheduler_metadata(
                batch_size,
                1,
                seqlen,
                q_heads,
                kv_heads,
                head_dim,
                seqlens,
                torch.bfloat16,
                page_size=page_size,
                causal=True,
                num_splits=sp,
            )

            out_ref = flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=pt,
                cache_seqlens=seqlens,
                softmax_scale=scale,
                causal=True,
                num_splits=0,
                scheduler_metadata=sm0,
            )
            out_tuned = flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=pt,
                cache_seqlens=seqlens,
                softmax_scale=scale,
                causal=True,
                num_splits=sp,
                scheduler_metadata=sm1,
            )
            cos = F.cosine_similarity(
                out_ref.float().flatten(), out_tuned.float().flatten(), dim=0
            ).item()
            self.assertGreater(
                cos, 0.9999, f"cos too low ({cos}) for {(kv_heads, head_dim, batch_size)}"
            )
            torch.testing.assert_close(out_tuned, out_ref, rtol=1e-2, atol=1e-2)

            # CUDA Graph capture & replay safety
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_graph = flash_attn_with_kvcache(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=pt,
                    cache_seqlens=seqlens,
                    softmax_scale=scale,
                    causal=True,
                    num_splits=sp,
                    scheduler_metadata=sm1,
                )
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_tuned, out_graph))


if __name__ == "__main__":
    unittest.main()
