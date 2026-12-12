"""CPU RMSNorm / RMSNormFused 验收测试。

说明：
  `python/minisgl/layers/norm.py` 中的 `_rmsnorm_cpu` 与 `_fused_add_rmsnorm_cpu`
  刻意留给开发者本人学习后手动实现。
  在手动补齐之前，本文件中的测试用例预期会因 `NotImplementedError("TODO(human): ...")` 失败；
  补齐之后，运行本文件即可验收 2D/3D 非连续、in-place 语义、float32/bfloat16 精度
  以及与 GPU FlashInfer 的一致性。
"""

from __future__ import annotations

import unittest

import torch

from minisgl.layers.norm import RMSNorm, RMSNormFused


def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.float()
    rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rms_inv * weight.float()).to(x.dtype)


class TestCPURMSNorm(unittest.TestCase):
    def test_rmsnorm_forward_2d(self):
        gen = torch.Generator().manual_seed(42)
        n, d = 13, 128
        eps = 1e-6

        for dtype in (torch.float32, torch.bfloat16):
            norm = RMSNorm(d, eps)
            norm.weight = torch.randn(d, generator=gen, dtype=dtype)
            x = torch.randn((n, d), generator=gen, dtype=dtype)
            x_orig = x.clone()

            y = norm.forward(x)
            ref = ref_rmsnorm(x_orig, norm.weight, eps)

            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, dtype)
            # forward must NOT mutate input x
            self.assertTrue(torch.equal(x, x_orig))
            tol = 1e-5 if dtype == torch.float32 else 1e-2
            self.assertLess((y.float() - ref.float()).abs().max().item(), tol)

    def test_rmsnorm_forward_inplace_3d_non_contiguous(self):
        """Simulate Qwen3 QK-Norm on non-contiguous 3D slices from qkv.split."""
        gen = torch.Generator().manual_seed(43)
        n, num_qo_heads, num_kv_heads, head_dim = 7, 8, 2, 64
        qo_dim = num_qo_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        eps = 1e-6

        for dtype in (torch.float32, torch.bfloat16):
            q_norm = RMSNorm(head_dim, eps)
            q_norm.weight = torch.randn(head_dim, generator=gen, dtype=dtype)

            qkv = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
            q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
            q_3d = q.view(-1, num_qo_heads, head_dim)
            self.assertFalse(q_3d.is_contiguous())

            q_orig = q_3d.clone()
            k_orig = k.clone()
            v_orig = v.clone()

            q_norm.forward_inplace(q_3d)
            ref = ref_rmsnorm(q_orig, q_norm.weight, eps)

            tol = 1e-5 if dtype == torch.float32 else 1e-2
            self.assertLess((q_3d.float() - ref.float()).abs().max().item(), tol)
            # Underlying qkv buffer must be updated in-place, while k and v stay unchanged
            self.assertTrue(torch.equal(qkv[:, :qo_dim].view(-1, num_qo_heads, head_dim), q_3d))
            self.assertTrue(torch.equal(k, k_orig))
            self.assertTrue(torch.equal(v, v_orig))

    def test_rmsnorm_fused_without_residual(self):
        gen = torch.Generator().manual_seed(44)
        n, d = 9, 128
        eps = 1e-6

        for dtype in (torch.float32, torch.bfloat16):
            fused = RMSNormFused(d, eps)
            fused.weight = torch.randn(d, generator=gen, dtype=dtype)
            x = torch.randn((n, d), generator=gen, dtype=dtype)
            x_orig = x.clone()

            out, residual = fused.forward(x, residual=None)
            ref = ref_rmsnorm(x_orig, fused.weight, eps)

            self.assertIs(residual, x)
            self.assertTrue(torch.equal(residual, x_orig))
            self.assertEqual(out.dtype, dtype)
            tol = 1e-5 if dtype == torch.float32 else 1e-2
            self.assertLess((out.float() - ref.float()).abs().max().item(), tol)

    def test_rmsnorm_fused_with_residual_inplace(self):
        gen = torch.Generator().manual_seed(45)
        n, d = 9, 128
        eps = 1e-6

        for dtype in (torch.float32, torch.bfloat16):
            fused = RMSNormFused(d, eps)
            fused.weight = torch.randn(d, generator=gen, dtype=dtype)
            x = torch.randn((n, d), generator=gen, dtype=dtype)
            residual = torch.randn((n, d), generator=gen, dtype=dtype)
            x_orig = x.clone()
            res_orig = residual.clone()

            out, res_out = fused.forward(x, residual)

            # Both x and residual must be updated in-place
            self.assertIs(out, x)
            self.assertIs(res_out, residual)

            expected_h = res_orig.float() + x_orig.float()
            expected_res = expected_h.to(dtype)
            expected_out = ref_rmsnorm(expected_h, fused.weight, eps).to(dtype)

            tol = 1e-5 if dtype == torch.float32 else 2e-2
            self.assertLess((residual.float() - expected_res.float()).abs().max().item(), tol)
            self.assertLess((x.float() - expected_out.float()).abs().max().item(), tol)

    def test_cpu_matches_flashinfer_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available for FlashInfer comparison")

        gen = torch.Generator().manual_seed(46)
        n, d = 8, 128
        eps = 1e-6
        dtype = torch.bfloat16

        weight = torch.randn(d, generator=gen, dtype=dtype)
        x = torch.randn((n, d), generator=gen, dtype=dtype)
        res = torch.randn((n, d), generator=gen, dtype=dtype)

        norm_cpu = RMSNorm(d, eps)
        norm_cpu.weight = weight.clone()
        norm_gpu = RMSNorm(d, eps)
        norm_gpu.weight = weight.cuda()

        y_cpu = norm_cpu.forward(x.clone())
        y_gpu = norm_gpu.forward(x.cuda()).cpu()
        self.assertLess((y_cpu.float() - y_gpu.float()).abs().max().item(), 2e-2)

        fused_cpu = RMSNormFused(d, eps)
        fused_cpu.weight = weight.clone()
        fused_gpu = RMSNormFused(d, eps)
        fused_gpu.weight = weight.cuda()

        xc, rc = x.clone(), res.clone()
        xg, rg = x.cuda(), res.cuda()
        fused_cpu.forward(xc, rc)
        fused_gpu.forward(xg, rg)
        self.assertLess((rc.float() - rg.cpu().float()).abs().max().item(), 2e-2)
        self.assertLess((xc.float() - xg.cpu().float()).abs().max().item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
