import unittest
import torch
import torch.nn.functional as F
from attention_lab.core import tiled_attention

class GQATests(unittest.TestCase):
    def test_forward_and_grad(self):
        torch.manual_seed(7)
        for hq, hk in ((4, 2), (4, 1), (2, 2)):
            for causal, window in ((False, None), (True, None), (True, 3)):
                q = torch.randn(1, hq, 7, 4, requires_grad=True)
                k = torch.randn(1, hk, 7, 4, requires_grad=True)
                v = torch.randn(1, hk, 7, 4, requires_grad=True)
                mask = None
                if causal:
                    qi = torch.arange(7)[:, None]
                    ki = torch.arange(7)[None, :]
                    mask = ki <= qi
                    if window is not None:
                        mask = mask & (ki > qi - window)
                actual = tiled_attention(q, k, v, block_q=3, block_k=2, causal=causal, window=window)
                kr = k.repeat_interleave(hq // hk, dim=1)
                vr = v.repeat_interleave(hq // hk, dim=1)
                ref = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask, dropout_p=0)
                torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
                a = torch.autograd.grad(actual.sum(), (q, k, v), retain_graph=True)
                b = torch.autograd.grad(ref.sum(), (q, k, v))
                for ga, gb in zip(a, b):
                    torch.testing.assert_close(ga, gb, atol=2e-5, rtol=2e-5)
    def test_invalid_heads(self):
        q = torch.randn(1, 3, 7, 4)
        k = torch.randn(1, 2, 7, 4)
        with self.assertRaises(ValueError):
            tiled_attention(q, k, k)
