import unittest

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail(), "Requires Sail/PPU device"
)
class TestSailGlmDecodeDualNormQuant(unittest.TestCase):
    def test_dual_rmsnorm_fp8_quant_matches_unfused(self):
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.hardware_backend.sail.sail_glm_decode_megakernel import (
            sail_dual_rmsnorm_fp8_quant,
        )
        from sglang.srt.layers.layernorm import RMSNorm

        torch.manual_seed(17)
        for q_dim, k_dim in ((1536, 512), (2048, 512)):
            norm_q = RMSNorm(q_dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
            norm_k = RMSNorm(k_dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
            norm_q.weight.data.copy_(
                torch.randn(q_dim, device="cuda", dtype=torch.bfloat16)
            )
            norm_k.weight.data.copy_(
                torch.randn(k_dim, device="cuda", dtype=torch.bfloat16)
            )
            for B in (1, 4, 8, 16, 32, 64):
                # Strided split views matching qkv_a_proj output [B, q_dim + k_dim + 64]
                latent = torch.randn(
                    (B, q_dim + k_dim + 64), device="cuda", dtype=torch.bfloat16
                )
                q_in, kv_in = latent.split([q_dim, k_dim + 64], dim=-1)
                k_in = kv_in[..., :k_dim]

                # Reference unfused 3-kernel sequence
                q_ref = norm_q(q_in)
                k_ref = norm_k(k_in)
                fq_ref, sq_ref = sglang_per_token_quant_fp8(q_ref)

                # Fused single-launch kernel
                q_fus, k_fus, fq_fus, sq_fus = sail_dual_rmsnorm_fp8_quant(
                    q_in, k_in, norm_q.weight, norm_k.weight, 1e-5, 1e-5
                )

                cos_q = F.cosine_similarity(
                    q_ref.float().flatten(), q_fus.float().flatten(), dim=0
                ).item()
                cos_k = F.cosine_similarity(
                    k_ref.float().flatten(), k_fus.float().flatten(), dim=0
                ).item()
                deq_ref = fq_ref.float() * sq_ref
                deq_fus = fq_fus.float() * sq_fus
                cos_fp8 = F.cosine_similarity(
                    deq_ref.flatten(), deq_fus.flatten(), dim=0
                ).item()
                self.assertGreater(cos_q, 0.9999, f"Q BF16 mismatch B={B} cos={cos_q}")
                self.assertGreater(cos_k, 0.9999, f"K BF16 mismatch B={B} cos={cos_k}")
                self.assertGreater(
                    cos_fp8, 0.9999, f"Q FP8 mismatch B={B} cos={cos_fp8}"
                )

    def test_dual_rmsnorm_fp8_quant_cuda_graph_safe(self):
        from sglang.srt.hardware_backend.sail.sail_glm_decode_megakernel import (
            sail_dual_rmsnorm_fp8_quant,
        )
        from sglang.srt.layers.layernorm import RMSNorm

        torch.manual_seed(29)
        q_dim, k_dim, B = 2048, 512, 32
        norm_q = RMSNorm(q_dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
        norm_k = RMSNorm(k_dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
        latent = torch.randn((B, q_dim + k_dim + 64), device="cuda", dtype=torch.bfloat16)
        q_in, kv_in = latent.split([q_dim, k_dim + 64], dim=-1)
        k_in = kv_in[..., :k_dim]

        # Warmup before capture
        ref = sail_dual_rmsnorm_fp8_quant(
            q_in, k_in, norm_q.weight, norm_k.weight, 1e-5, 1e-5
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = sail_dual_rmsnorm_fp8_quant(
                q_in, k_in, norm_q.weight, norm_k.weight, 1e-5, 1e-5
            )
        g.replay()
        torch.cuda.synchronize()

        for r, o in zip(ref, out):
            self.assertTrue(torch.equal(r, o))


if __name__ == "__main__":
    unittest.main()
