import unittest

import torch

from sglang.kernels.ops.moe.ep_moe_kernels import _fwd_kernel_ep_gather, ep_gather
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def _reference_ep_gather(
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    num_tokens = recv_topk_ids.shape[0]
    hidden_size = input_tensor.shape[1]
    out = torch.empty(
        (num_tokens, hidden_size),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    if num_tokens == 0:
        return out
    block_d = 128 if hidden_size % 1024 != 0 else 1024
    while hidden_size % block_d:
        block_d //= 2
    grid = (hidden_size // block_d, min(num_tokens, 1024))
    _fwd_kernel_ep_gather[grid](
        num_tokens,
        input_tensor,
        input_tensor.stride(0),
        input_tensor.stride(1),
        recv_topk_ids,
        recv_topk_ids.stride(0),
        recv_topk_ids.stride(1),
        recv_topk_weight,
        recv_topk_weight.stride(0),
        recv_topk_weight.stride(1),
        input_index,
        input_index.stride(0),
        input_index.stride(1),
        out,
        out.stride(0),
        out.stride(1),
        routed_scaling_factor,
        topk_num=recv_topk_ids.shape[1],
        num_warps=2,
        BLOCK_D=block_d,
    )
    return out


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA/PPU device")
class TestEpGatherVec(unittest.TestCase):
    def _make_inputs(
        self, num_tokens: int, hidden_size: int, topk: int, dtype: torch.dtype
    ):
        total_src = max(num_tokens * topk, 1)
        inp = torch.randn((total_src, hidden_size), dtype=dtype, device="cuda")
        topk_ids = torch.randint(
            -1, 16, (num_tokens, topk), dtype=torch.int32, device="cuda"
        )
        topk_weights = torch.rand(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        input_index = torch.randint(
            0, total_src, (num_tokens, topk), dtype=torch.int32, device="cuda"
        )
        return inp, topk_ids, topk_weights, input_index

    def test_vectorized_matches_baseline_across_shapes(self):
        torch.manual_seed(7)
        cases = [
            (1, 2048, 8, torch.bfloat16, 1.0),
            (4, 2048, 8, torch.bfloat16, 2.5),
            (16, 4096, 8, torch.bfloat16, 1.0),
            (32, 2048, 4, torch.bfloat16, 0.75),
            (64, 7168, 8, torch.bfloat16, 1.0),
            (8, 1024, 2, torch.float16, 1.25),
            (16, 3072, 16, torch.bfloat16, 1.0),
            # Fallback paths: >64 tokens, non-power-of-two topk, non-64-aligned H
            (96, 2048, 8, torch.bfloat16, 1.0),
            (8, 2048, 6, torch.bfloat16, 1.0),
            (8, 160, 4, torch.bfloat16, 1.0),
        ]
        for num_tokens, hidden_size, topk, dtype, scale in cases:
            inp, topk_ids, topk_weights, input_index = self._make_inputs(
                num_tokens, hidden_size, topk, dtype
            )
            out_ref = _reference_ep_gather(
                inp, topk_ids, topk_weights, input_index, routed_scaling_factor=scale
            )
            out_got = torch.empty_like(out_ref)
            ep_gather(
                inp,
                topk_ids,
                topk_weights,
                input_index,
                out_got,
                routed_scaling_factor=scale,
            )
            atol = 1e-2 if dtype == torch.bfloat16 else 5e-3
            torch.testing.assert_close(out_got, out_ref, rtol=1e-2, atol=atol)

    def test_all_masked_and_empty_inputs(self):
        inp, topk_ids, topk_weights, input_index = self._make_inputs(
            8, 2048, 8, torch.bfloat16
        )
        topk_ids.fill_(-1)
        out = torch.ones((8, 2048), dtype=torch.bfloat16, device="cuda")
        ep_gather(inp, topk_ids, topk_weights, input_index, out)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

        empty_out = torch.empty((0, 2048), dtype=torch.bfloat16, device="cuda")
        ep_gather(
            inp,
            topk_ids[:0],
            topk_weights[:0],
            input_index[:0],
            empty_out,
        )
        self.assertEqual(empty_out.shape, (0, 2048))

    def test_cuda_graph_capture_and_replay(self):
        torch.manual_seed(13)
        inp, topk_ids, topk_weights, input_index = self._make_inputs(
            16, 4096, 8, torch.bfloat16
        )
        ref = torch.empty((16, 4096), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((16, 4096), dtype=torch.bfloat16, device="cuda")
        ep_gather(inp, topk_ids, topk_weights, input_index, ref)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ep_gather(inp, topk_ids, topk_weights, input_index, out)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref, out))


if __name__ == "__main__":
    unittest.main()
