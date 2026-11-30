手写:

```python
def _attn(self, q, k , v, attn_mask=None):
        scores = torch.matmul(q, k.transpose(-2,-1))
        if self.scale: scores = scores/math.sqrt(v.size(-1))
        nd, ns = scores.size(-2), scores.size(-1)
        if attn_mask is not None: scores = scores + attn_mask
        scores = self.softmax(scores)
        scores = self.dropout(scores)
        outputs = torch.matmul(scores, v)

        return outputs


mask = self.bias[..., :q.size(-2), :q.size(-2)]

out = self._attn(q,k,v, attn_mask = mask)
```

