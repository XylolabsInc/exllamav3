"""Plain PyTorch math for Ling DSpark text blocks."""
import torch


def interleaved_rope(x, positions, inv_freq):
    """Rotate even/odd pairs of (batch, time, [heads,] channels) at absolute positions."""
    phase = positions.float().unsqueeze(-1) * inv_freq
    if x.ndim == 4:
        phase = phase.unsqueeze(-2)
    cos, sin = phase.cos(), phase.sin()
    work = x.float()
    even, odd = work[..., ::2], work[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(x.dtype)


def block_mla(q, q_rope, block_latent, block_rope, history, w_k, w_v, scale, gate_logits):
    """Correctness-first path. History already contains exactly the visible rows for each request.

    Absorb the K up-projection into Q and up-project V after the weighted sum, so the
    2048 history rows stay compact. Every block query uses the same bidirectional key set.
    """
    q_latent = torch.einsum("bthd,hrd->bhtr", q.float(), w_k.float())
    q_rope = q_rope.float().transpose(1, 2)
    weighted_rows = []
    for i, (previous_latent, previous_rope) in enumerate(history):
        latent = torch.cat((previous_latent, block_latent[i]), dim=0).float()
        keys_rope = torch.cat((previous_rope, block_rope[i]), dim=0).float()
        scores = q_latent[i] @ latent.T + q_rope[i] @ keys_rope.T
        weighted_rows.append((scores * scale).softmax(dim=-1) @ latent)
    values = torch.einsum("bhtr,hrd->bthd", torch.stack(weighted_rows), w_v.float())
    return values * gate_logits.float().sigmoid().unsqueeze(-1)


def append_geometry(position, start, length, capacity, window, margin):
    """Return the new absolute start, the old rows to keep and the new rows to skip."""
    end = position + length
    if end - start > capacity:
        start = end - window - margin
    return start, max(0, position - start), max(0, start - position)


def greedy_markov(logits, anchor, embed_previous, project_bias, adjusted_logits=None):
    """Walk from the anchor, carrying each selected ID into the next row's bias."""
    tokens = [anchor]
    previous_embeddings = []
    for row in logits.unbind(dim=1):
        embedding = embed_previous(tokens[-1])
        previous_embeddings.append(embedding)
        adjusted = row.float() + project_bias(embedding).float()
        if adjusted_logits is not None:
            adjusted_logits.append(adjusted)
        tokens.append(adjusted.argmax(dim=-1))
    return torch.stack(tokens, dim=1), torch.stack(previous_embeddings, dim=1)
