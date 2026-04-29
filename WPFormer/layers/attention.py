import torch
from attr.validators import max_len
from torch import nn, Tensor
from typing import Optional
import torch.nn.functional as F
import numpy as np

import math


class LiteCointAttention(nn.Module):
    """适配B*C输入维度的轻量级协整注意力"""

    def __init__(self, d_model, max_len):
        super().__init__()
        self.rel_pos = RelativePositionalEncoding(d_model, max_len)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        self.channel_recover = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: [B*C, T, D]
        BC, T, D = x.size()

        x = x + self.rel_pos.pe[:, :T, :]

        attn_out, _ = self.attn(x, x, x)

        return self.channel_recover(attn_out)


class RelativePositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=1024):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        T = x.size(1)
        return x + self.pe[:, :T, :]
class _MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, res_attention=False, attn_dropout=0., proj_dropout=0.,
                 qkv_bias=True, lsa=False, pos=None,
                 use_deformable=False, kernel_size=5, n_groups=4, no_off=False, rpb=True,use_coint=False, coint_config=None):
        """Multi Head Attention Layer
        Input shape:
            Q:       [batch_size (bs) x max_q_len x d_model]
            K, V:    [batch_size (bs) x q_len x d_model]
            mask:    [q_len x q_len]
        """
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v

        self.n_heads, self.d_k, self.d_v = n_heads, d_k, d_v
        self.use_deformable = use_deformable
        self.kernel_size = kernel_size
        self.n_groups = n_groups
        self.no_off = no_off
        self.rpb = rpb

        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=qkv_bias)

        self.pos = pos
        self.P_Q = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        self.P_K = nn.Linear(d_model, d_k * n_heads, bias=qkv_bias)
        if self.use_deformable:
            self.offset_generator = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                          padding=kernel_size // 2, groups=n_groups),
                nn.GELU(),
                nn.Conv1d(d_model, 1, kernel_size=1)
            )
            if self.rpb:
                max_len = 1024
                self.relative_position_bias_table = nn.Parameter(
                    torch.zeros(1, n_heads, max_len, max_len))
                nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

        # Scaled Dot-Product Attention (multiple heads)
        self.res_attention = res_attention
        self.sdp_attn = _ScaledDotProductAttention(d_model, n_heads, attn_dropout=attn_dropout,
                                                   res_attention=self.res_attention, lsa=lsa,
                                                   no_off=self.no_off)

        # Poject output
        self.to_out = nn.Sequential(nn.Linear(n_heads * d_v, d_model), nn.Dropout(proj_dropout))

        self.use_coint = use_coint
        if use_coint:
            self.coint_attn = LiteCointAttention(
                d_model=d_model,
                max_len=coint_config.get('max_len', 720)
            )
            self.gate = nn.Parameter(torch.tensor(0.5))

    def deform_sample(self, x: Tensor, offset: Tensor):
        """处理B×N维度的采样函数"""
        BN, P, C = x.shape
        device = x.device
        base_grid = torch.arange(P, device=device).float().view(1, P, 1).expand(BN, -1, -1)
        vgrid = base_grid + offset

        vgrid_normalized = (2.0 * vgrid / max(P - 1, 1)) - 1.0

        grid_2d = torch.cat([
            vgrid_normalized,
            torch.zeros(BN, P, 1, device=device)
        ], dim=-1)

        x_2d = x.permute(0, 2, 1).unsqueeze(-1)

        x_sampled = F.grid_sample(
            x_2d,
            grid_2d.unsqueeze(1),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )

        return x_sampled.squeeze(2).permute(0, 2, 1)
    def forward(self, Q: Tensor, K: Optional[Tensor] = None, V: Optional[Tensor] = None, prev: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None, attn_mask: Optional[Tensor] = None):
        bs = Q.size(0)

        if K is None: K = Q
        if V is None: V = Q
        if self.use_deformable:
            offset = self.offset_generator(K.permute(0, 2, 1)).permute(0, 2, 1)

            if offset.dim() == 2:
                offset = offset.unsqueeze(-1)

            if not self.no_off:
                offset = offset.tanh().mul(self.kernel_size)

            K = self.deform_sample(K, offset)
            V = self.deform_sample(V, offset)

        # Linear (+ split in multiple heads)
        q_s = self.W_Q(Q).view(bs, -1, self.n_heads, self.d_k).transpose(1,
                                                                         2)  # q_s    : [bs x n_heads x max_q_len x d_k]
        k_s = self.W_K(K).view(bs, -1, self.n_heads, self.d_k).permute(0, 2, 3,
                                                                       1)  # k_s    : [bs x n_heads x d_k x q_len] - transpose(1,2) + transpose(2,3)
        v_s = self.W_V(V).view(bs, -1, self.n_heads, self.d_v).transpose(1, 2)  # v_s    : [bs x n_heads x q_len x d_v]

        q_p = self.P_Q(self.pos).view(1, -1, self.n_heads, self.d_k).transpose(1, 2)
        k_p = self.P_K(self.pos).view(1, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)

        # Apply Scaled Dot-Product Attention (multiple heads)
        if self.res_attention:
            output, attn_weights, attn_scores = self.sdp_attn(q_s, k_s, v_s, prev=prev,
                                                              key_padding_mask=key_padding_mask, attn_mask=attn_mask,
                                                              q_p=q_p, k_p=k_p)
        else:
            output, attn_weights = self.sdp_attn(q_s, k_s, v_s, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        # output: [bs x n_heads x q_len x d_v], attn: [bs x n_heads x q_len x q_len], scores: [bs x n_heads x max_q_len x q_len]

        # back to the original inputs dimensions
        output = output.transpose(1, 2).contiguous().view(bs, -1,
                                                          self.n_heads * self.d_v)  # output: [bs x q_len x n_heads * d_v]
        output = self.to_out(output)

        if self.use_coint:
            coint_out = self.coint_attn(Q)

            coint_out = coint_out.transpose(1, 2)

            deform_out = output
            gate = torch.sigmoid(self.gate)
            coint_out=coint_out.permute(0,2,1)
            output = gate * deform_out + (1 - gate) * coint_out
        if self.res_attention:
            return output, attn_weights, attn_scores
        else:
            return output, attn_weights


class _ScaledDotProductAttention(nn.Module):
    r"""Scaled Dot-Product Attention module (Attention is all you need by Vaswani et al., 2017) with optional residual attention from previous layer
    (Realformer: Transformer likes residual attention by He et al, 2020) and locality self sttention (Vision Transformer for Small-Size Datasets
    by Lee et al, 2021)"""

    def __init__(self, d_model, n_heads, attn_dropout=0., res_attention=False, lsa=False,no_off=False):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        head_dim = d_model // n_heads
        self.scale = nn.Parameter(torch.tensor((head_dim * 1) ** -0.5), requires_grad=lsa)
        self.lsa = lsa
        self.no_off = no_off

    def forward(self, q: Tensor, k: Tensor, v: Tensor, prev: Optional[Tensor] = None,
                key_padding_mask: Optional[Tensor] = None, attn_mask: Optional[Tensor] = None,
                q_p=None, k_p=None):
        '''
        Input shape:
            q               : [bs x n_heads x max_q_len x d_k]
            k               : [bs x n_heads x d_k x seq_len]
            v               : [bs x n_heads x seq_len x d_v]
            prev            : [bs x n_heads x q_len x seq_len]
            key_padding_mask: [bs x seq_len]
            attn_mask       : [1 x seq_len x seq_len]
        Output shape:
            output:  [bs x n_heads x q_len x d_v]
            attn   : [bs x n_heads x q_len x seq_len]
            scores : [bs x n_heads x q_len x seq_len]
        '''
        if self.no_off:
            bs, n_heads, d_k, seq_len = k.size()
            target_len = q.size(2)  # max_q_len
            v = v.permute(0, 1, 3, 2)

            k = k.contiguous().view(-1, k.size(-2), k.size(-1))
            k = F.adaptive_avg_pool1d(k, target_len)

            v = v.contiguous().view(-1, v.size(-2), v.size(-1))
            v = F.adaptive_avg_pool1d(v, target_len)

            k = k.view(bs, n_heads, -1, target_len)

            v = v.view(bs, n_heads, v.size(-2), target_len)
            v = v.permute(0, 1, 3, 2)


        # Scaled MatMul (q, k) - similarity scores for all pairs of positions in an input sequence
        attn_scores = torch.matmul(q, k) * self.scale  # attn_scores : [bs x n_heads x max_q_len x q_len]
        attn_scores += torch.matmul(q_p, k) * self.scale
        attn_scores += torch.matmul(q, k_p) * self.scale

        # Add pre-softmax attention scores from the previous layer (optional)
        if prev is not None: attn_scores = attn_scores + prev

        # Attention mask (optional)
        if attn_mask is not None:  # attn_mask with shape [q_len x seq_len] - only used when q_len == seq_len
            if attn_mask.dtype == torch.bool:
                attn_scores.masked_fill_(attn_mask, -np.inf)
            else:
                attn_scores += attn_mask

        # Key padding mask (optional)
        if key_padding_mask is not None:  # mask with shape [bs x q_len] (only when max_w_len == q_len)
            attn_scores.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), -np.inf)

        # normalize the attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # compute the new values given the attention weights
        output = torch.matmul(attn_weights, v)

        if self.res_attention:
            return output, attn_weights, attn_scores
        else:
            return output, attn_weights


