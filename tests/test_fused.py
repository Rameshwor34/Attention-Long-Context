import importlib.util
import unittest
import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "needs Triton and CUDA")
class Fused(unittest.TestCase):
    def test_full_grouped_and_narrow(self):
        from attention_lab.fused import fused_attention
        torch.manual_seed(17)
        for dim, n, kv, w in [(32, 1, 1, None), (64, 129, 2, 1),
                              (64, 137, 4, None), (128, 192, 1, 65),
                              (64, 513, 2, 512), (64, 259, 2, None), (64, 513, 2, 7)]:
            with self.subTest(dim=dim, length=n, kv=kv, window=w):
                q = torch.randn(2, 4, n, dim, device="cuda", dtype=torch.float16)
                k = torch.randn(2, kv, n, dim, device="cuda", dtype=torch.float16)
                v = torch.randn_like(k)
                ids = torch.arange(n, device=q.device)
                delta = ids[:, None] - ids[None, :]
                mask = (delta >= 0) & (delta < (w or n))
                kr, vr = (x.repeat_interleave(4//kv, 1).float() for x in (k, v))
                ref = F.scaled_dot_product_attention(q.float(), kr, vr, attn_mask=mask)
                torch.testing.assert_close(fused_attention(q,k,v,window=w).float(), ref, atol=.003, rtol=.003)

    def test_reject_backward(self):
        from attention_lab.fused import fused_attention
        x = torch.ones(1, 1, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True)
        with self.assertRaises(ValueError):
            fused_attention(x, x, x)
