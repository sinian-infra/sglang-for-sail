import unittest

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.bf16_12bit_weights import (
    _pack_dense_cached,
    is_sail_12bit_bf16_enabled,
    is_sail_12bit_dense_shape,
    prepack_sail_12bit_dense,
    try_sail_12bit_dense,
    unpack_sail_12bit_dense,
    verify_12bit_accuracy,
)
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() >= 89,
    "Requires Sail/PPU SM89+ device",
)
class TestSailBf1612BitWeights(unittest.TestCase):
    def test_opt_in_flag_default_off(self):
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(False):
            self.assertFalse(is_sail_12bit_bf16_enabled())
            x = torch.randn((4, 4096), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((8192, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            out = torch.empty((4, 8192), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(try_sail_12bit_dense(x, w, out))

    def test_exact_zero_and_accuracy_gate(self):
        torch.manual_seed(0)
        # Normal LLM-like BF16 weight with exact zeros passes accuracy gate
        w_ok = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.02
        w_ok[:, ::17] = 0.0
        self.assertTrue(verify_12bit_accuracy(w_ok))

        # Extreme wide-dynamic-range outlier (>2^8 ratio with large tail) must be rejected
        w_bad = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda") * 0.05
        w_bad[:, 0] = 64.0
        self.assertFalse(verify_12bit_accuracy(w_bad))

        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            packed = _pack_dense_cached(w_ok, 256, 256)
            self.assertIsNotNone(packed)
            self.assertIsNot(packed, False)
            unpacked = unpack_sail_12bit_dense(packed, w_ok.shape)
            # Exact zeros must reconstruct as exact 0.0
            self.assertTrue(torch.equal(unpacked[:, ::17], torch.zeros_like(w_ok[:, ::17])))
            rel_l2 = (
                (unpacked.float() - w_ok.float()).norm()
                / w_ok.float().norm().clamp_min(1e-8)
            ).item()
            self.assertLess(rel_l2, 1e-4)

    def test_dense_and_splitk_gemm_accuracy_and_cuda_graph(self):
        torch.manual_seed(42)
        with envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.override(True):
            # Covers non-SplitK wide MLP, Split-K=4 narrow down_proj, and lm_head
            shapes = [
                (1, 12288, 4096),
                (16, 12288, 4096),
                (4, 4096, 12288),  # Split-K=4 path
                (32, 4096, 12288),  # Split-K=4 path
                (16, 32768, 4096),  # Wide N / lm_head-like
                (64, 32768, 4096),  # M > 32 BM=64 tile
            ]
            for m, n, k in shapes:
                self.assertTrue(is_sail_12bit_dense_shape(n, k))
                x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.5
                w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
                self.assertTrue(prepack_sail_12bit_dense(w))

                out_ref = torch.matmul(x, w.T)
                out_12 = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                self.assertTrue(try_sail_12bit_dense(x, w, out_12))

                cos = F.cosine_similarity(
                    out_ref.float().flatten(), out_12.float().flatten(), dim=0
                ).item()
                rel_l2 = (
                    (out_12.float() - out_ref.float()).norm()
                    / out_ref.float().norm().clamp_min(1e-6)
                ).item()
                self.assertGreater(cos, 0.9999, f"shape={(m, n, k)} cos={cos}")
                self.assertLess(rel_l2, 5e-3, f"shape={(m, n, k)} rel_l2={rel_l2}")

            # CUDA Graph capture & replay bit-exactness
            x_g = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.5
            w_g = torch.randn((12288, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
            self.assertTrue(prepack_sail_12bit_dense(w_g))
            ref_g = torch.empty((8, 12288), dtype=torch.bfloat16, device="cuda")
            out_g = torch.empty((8, 12288), dtype=torch.bfloat16, device="cuda")
            self.assertTrue(try_sail_12bit_dense(x_g, w_g, ref_g))
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ok = try_sail_12bit_dense(x_g, w_g, out_g)
                self.assertTrue(ok)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(ref_g, out_g))


if __name__ == "__main__":
    unittest.main()
