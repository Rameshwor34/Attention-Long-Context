import unittest
import torch
import torch.nn.functional as F
from attention_lab.core import tiled_attention, apply_rope


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.q = torch.randn(2, 2, 17, 8)
        self.k = torch.randn_like(self.q)
        self.v = torch.randn_like(self.q)

    def reference(self, causal=False, window=None):
        n = self.q.shape[-2]
        i = torch.arange(n)[:, None]
        j = torch.arange(n)[None, :]
        mask = None if not causal else (j <= i)
        if window is not None:
            mask = mask & (j > i - window)
        return F.scaled_dot_product_attention(self.q, self.k, self.v, attn_mask=mask, dropout_p=0.0)

    def test_forward_tiles_and_masks(self):
        for causal, window in ((False, None), (True, None), (True, 1), (True, 4), (True, 32)):
            with self.subTest(causal=causal, window=window):
                actual = tiled_attention(self.q, self.k, self.v, block_q=5, block_k=6, causal=causal, window=window)
                torch.testing.assert_close(actual, self.reference(causal, window), atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_cuda_fp16_window_boundaries(self):
        shape = (1, 4, 769, 64)
        q, k, v = [torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3)]
        pos = torch.arange(shape[2], device=q.device)
        distance = pos[:, None] - pos[None, :]
        for window in (1, 255, 256, 257, 1024):
            with self.subTest(window=window):
                mask = (distance >= 0) & (distance < window)
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                actual = tiled_attention(q, k, v, block_q=256, block_k=256,
                                         causal=True, window=window)
                torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)

    def test_gradients(self):
        inputs = [x.clone().requires_grad_() for x in (self.q, self.k, self.v)]
        ref_inputs = [x.detach().clone().requires_grad_() for x in inputs]
        y = tiled_attention(*inputs, block_q=5, block_k=6, causal=True, window=4)
        n = self.q.shape[-2]
        i, j = torch.arange(n)[:, None], torch.arange(n)[None, :]
        ref = F.scaled_dot_product_attention(*ref_inputs, attn_mask=(j <= i) & (j > i-4), dropout_p=0.0)
        grad = torch.randn_like(y)
        y.backward(grad); ref.backward(grad)
        for x, r in zip(inputs, ref_inputs):
            torch.testing.assert_close(x.grad, r.grad, atol=3e-5, rtol=3e-5)

    def test_rope_norm_and_offset(self):
        y = apply_rope(self.q)
        torch.testing.assert_close(y[..., 0, :], self.q[..., 0, :])
        torch.testing.assert_close(y.norm(dim=-1), self.q.norm(dim=-1), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(y[..., 7:, :], apply_rope(self.q[..., 7:, :], offset=7))

    def test_validation(self):
        with self.assertRaises(ValueError): tiled_attention(self.q, self.k, self.v, window=4)
        with self.assertRaises(ValueError): tiled_attention(self.q, self.k, self.v, block_k=0)
        with self.assertRaises(ValueError): apply_rope(self.q[..., :7])


if __name__ == "__main__": unittest.main()
