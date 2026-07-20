from __future__ import annotations

from typing import Dict, Optional, Sequence, Set

import torch
import torch.nn as nn

from .utils import cosine_mean, ratio_norm, tensor_stat


class FlowProjection(nn.Module):
    def __init__(self, in_feat: int):
        super().__init__()
        self.proj = nn.Linear(in_feat, 1, bias=False)
        if in_feat == 1:
            nn.init.ones_(self.proj.weight)
        else:
            nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, x):
        return self.proj(x).squeeze(-1)


class TemporalEncoder(nn.Module):
    def __init__(self, in_len: int, d_model: int, num_tod: int = 288, dropout: float = 0.1):
        super().__init__()
        self.ip = nn.Linear(in_len, d_model)
        self.te = nn.Embedding(num_tod, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_flow, tod, return_parts: bool = False):
        temporal_raw = self.ip(x_flow.permute(0, 2, 1))
        tod_raw = self.te(tod.squeeze(-1))
        tod_expand = tod_raw.unsqueeze(1).expand(-1, x_flow.shape[2], -1)
        fused_input = torch.cat([temporal_raw, tod_expand], dim=-1)
        out = self.norm(self.mlp(fused_input))
        if return_parts:
            return out, {
                "temporal_raw": temporal_raw,
                "tod_raw": tod_raw,
                "tod_expand": tod_expand,
                "fused_input": fused_input,
            }
        return out


class FFNFusionLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x + self.ffn(x))


class PopulationFieldMixer(nn.Module):
    """Shared no-state global population-field mixer used at every layer position."""

    def __init__(self, num_nodes: int, d_model: int, dropout: float = 0.1, gate_sat_eps: float = 0.05):
        super().__init__()
        self.num_nodes = num_nodes
        self.gate_sat_eps = gate_sat_eps

        self.field_gate = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )
        self.context_norm = nn.LayerNorm(d_model)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.node_update = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, x_flow, tod=None, verbose: bool = False, return_parts: bool = False):
        _, n, _ = h.shape

        last = x_flow[:, -1, :]
        win_mean = x_flow.mean(dim=1)
        win_std = x_flow.std(dim=1, unbiased=False)
        slope = x_flow[:, -1, :] - x_flow[:, 0, :]
        global_state = torch.stack(
            [
                last.mean(dim=1),
                win_mean.mean(dim=1),
                win_std.mean(dim=1),
                slope.abs().mean(dim=1),
            ],
            dim=-1,
        )

        z_global = h.mean(dim=1)
        node_centered = h - z_global.unsqueeze(1)
        field_gate = self.field_gate(global_state)
        context_raw = self.context_mlp(self.context_norm(z_global))
        context = context_raw * field_gate

        context_expand = context.unsqueeze(1).expand(-1, n, -1)
        node_context = torch.cat([h, context_expand], dim=-1)
        update = self.node_update(node_context)
        alpha = self.out_gate(node_context)
        h_sp = alpha * update
        out = self.norm(h + h_sp)

        gate_eps = self.gate_sat_eps
        diag = {
            "field_gate_mean": field_gate.mean().detach(),
            "field_gate_std": field_gate.std(unbiased=False).detach(),
            "field_gate_min": field_gate.min().detach(),
            "field_gate_max": field_gate.max().detach(),
            "field_gate_sat_low": (field_gate < gate_eps).float().mean().detach(),
            "field_gate_sat_high": (field_gate > 1.0 - gate_eps).float().mean().detach(),
            "global_state_std": global_state.std(unbiased=False).detach(),
            "z_global_norm": z_global.norm(dim=-1).mean().detach(),
            "node_dispersion": node_centered.norm(dim=-1).mean().detach(),
            "context_raw_norm": context_raw.norm(dim=-1).mean().detach(),
            "context_norm": context.norm(dim=-1).mean().detach(),
            "gate_effect_ratio": ratio_norm(context, context_raw).detach(),
            "out_gate_mean": alpha.mean().detach(),
            "out_gate_std": alpha.std(unbiased=False).detach(),
            "out_gate_sat_low": (alpha < gate_eps).float().mean().detach(),
            "out_gate_sat_high": (alpha > 1.0 - gate_eps).float().mean().detach(),
            "update_norm": update.norm(dim=-1).mean().detach(),
            "h_sp_norm": h_sp.norm(dim=-1).mean().detach(),
            "spatial_to_input_ratio": ratio_norm(h_sp, h).detach(),
            "input_output_cosine": cosine_mean(h, out).detach(),
        }

        if verbose:
            tensor_stat("global_state[4]", global_state)
            tensor_stat("population z_global", z_global)
            tensor_stat("field_gate", field_gate)
            tensor_stat("context_raw", context_raw)
            tensor_stat("gated_context", context)
            tensor_stat("out_gate alpha", alpha)
            tensor_stat("population_update", h_sp)
            print("    population source : uniform mean over all node hidden states")
            print("    gate input        : mean(last/mean/std/abs-slope)")
            print("    NodeStateEncoder  : OFF")
            print("    node selection    : OFF")
            print("    adaptive graph    : OFF")
            print("    pairwise attention: OFF")

        parts = None
        if return_parts:
            parts = {
                "global_state": global_state,
                "z_global": z_global,
                "field_gate": field_gate,
                "context_raw": context_raw,
                "context": context,
                "update": update,
                "alpha": alpha,
                "h_sp": h_sp,
                "out": out,
            }
        return out, diag, parts


class PopField(nn.Module):
    """Graph-free spatiotemporal forecasting model with population-field interaction."""

    def __init__(
        self,
        num_nodes: int,
        input_len: int = 12,
        output_len: int = 12,
        in_feat: int = 1,
        d_model: int = 64,
        num_layers: int = 2,
        num_tod: int = 288,
        dropout: float = 0.1,
        use_last_residual: bool = True,
        stable_init: bool = True,
        gate_sat_eps: float = 0.05,
        use_flow_projection: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.output_len = output_len
        self.in_feat = in_feat
        self.d_model = d_model
        self.num_layers = num_layers
        self.use_last_residual = use_last_residual
        self.stable_init = stable_init
        self.use_flow_projection = use_flow_projection

        self.flow_proj = FlowProjection(in_feat) if use_flow_projection else None
        self.temporal_enc = TemporalEncoder(input_len, d_model, num_tod=num_tod, dropout=dropout)
        self.node_emb = nn.Embedding(num_nodes, d_model)
        self.layers = nn.ModuleList([FFNFusionLayer(d_model, dropout) for _ in range(num_layers)])

        # Intentionally shared across layer positions, matching the original experiment code.
        self.spatial_mixer = PopulationFieldMixer(
            num_nodes=num_nodes,
            d_model=d_model,
            dropout=dropout,
            gate_sat_eps=gate_sat_eps,
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_len),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and (self.flow_proj is None or m is not self.flow_proj.proj):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.01)
        if self.stable_init:
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)

    def decode_hidden(self, h: torch.Tensor, x_flow: torch.Tensor) -> torch.Tensor:
        delta = self.decoder(h)
        if self.use_last_residual:
            pred = x_flow[:, -1, :].unsqueeze(-1) + delta
        else:
            pred = delta
        return pred.permute(0, 2, 1).unsqueeze(-1)

    def forward(
        self,
        x,
        tod,
        verbose: bool = False,
        return_diag: bool = False,
        return_states: bool = False,
        layer_control: Optional[Dict] = None,
    ):
        """
        layer_control is diagnostic-only. With None, the training/inference path is unchanged.

        Supported keys:
          skip_layers: set of layer positions to bypass entirely
          skip_ffn: set of layer positions whose FFN is bypassed
          skip_spatial: set of layer positions whose population-field update is bypassed
          layer_order: FFN module order, e.g. [1, 0] for a two-layer order test
        """
        control = layer_control or {}
        skip_layers: Set[int] = set(control.get("skip_layers", set()))
        skip_ffn: Set[int] = set(control.get("skip_ffn", set()))
        skip_spatial: Set[int] = set(control.get("skip_spatial", set()))
        layer_order: Sequence[int] = control.get("layer_order", list(range(self.num_layers)))
        if len(layer_order) != self.num_layers:
            raise ValueError("layer_order length must equal num_layers")

        if self.flow_proj is not None:
            x_flow = self.flow_proj(x)
        else:
            if x.shape[-1] != 1:
                raise ValueError("Direct single-target input requires x.shape[-1] == 1")
            x_flow = x.squeeze(-1)

        h_temporal, enc_parts = self.temporal_enc(x_flow, tod, return_parts=True)
        diag = {
            "x_flow_std": x_flow.std(unbiased=False).detach(),
            "temporal_raw_std": enc_parts["temporal_raw"].std(unbiased=False).detach(),
            "tod_embedding_norm": enc_parts["tod_raw"].norm(dim=-1).mean().detach(),
            "temporal_out_std": h_temporal.std(unbiased=False).detach(),
        }
        if self.flow_proj is not None:
            diag.update({
                "flow_proj_weight_mean": self.flow_proj.proj.weight.mean().detach(),
                "flow_proj_weight_std": self.flow_proj.proj.weight.std(unbiased=False).detach(),
            })

        if verbose:
            tensor_stat("x_flow", x_flow)
            tensor_stat("temporal_raw", enc_parts["temporal_raw"])
            tensor_stat("tod_embedding", enc_parts["tod_raw"])
            tensor_stat("h_temporal", h_temporal)

        node_id = torch.arange(self.num_nodes, device=x.device)
        node_e_single = self.node_emb(node_id)
        node_e = node_e_single.unsqueeze(0).expand(x.shape[0], -1, -1)
        h = h_temporal + node_e

        diag.update(
            {
                "node_embedding_norm": node_e_single.norm(dim=-1).mean().detach(),
                "node_embedding_across_node_std": node_e_single.std(dim=0, unbiased=False).mean().detach(),
                "node_embedding_to_temporal_ratio": ratio_norm(node_e, h_temporal).detach(),
                "node_added_change_ratio": ratio_norm(node_e, h_temporal).detach(),
                "temporal_vs_nodeadded_cosine": cosine_mean(h_temporal, h).detach(),
            }
        )

        if verbose:
            tensor_stat("node_embedding", node_e_single)
            tensor_stat("h_after_node_embedding", h)

        states = None
        if return_states:
            states = {
                "x_flow": x_flow,
                "h_base": h,
                "layer_inputs": [],
                "h_ffn": [],
                "h_outputs": [],
                "ffn_delta": [],
                "spatial_delta": [],
                "total_delta": [],
                "spatial_parts": [],
                "module_indices": [],
            }

        for pos in range(self.num_layers):
            module_idx = int(layer_order[pos])
            if module_idx < 0 or module_idx >= self.num_layers:
                raise ValueError(f"Invalid layer module index: {module_idx}")

            h_layer_in = h
            if pos in skip_layers:
                h_ffn = h_layer_in
                h_out = h_layer_in
                sp_diag = {}
                sp_parts = None
            else:
                h_ffn = h_layer_in if pos in skip_ffn else self.layers[module_idx](h_layer_in)
                if pos in skip_spatial:
                    h_out = h_ffn
                    sp_diag = {}
                    sp_parts = None
                else:
                    h_out, sp_diag, sp_parts = self.spatial_mixer(
                        h_ffn,
                        x_flow,
                        tod=tod,
                        verbose=(verbose and pos == 0),
                        return_parts=return_states,
                    )

            ffn_change = h_ffn - h_layer_in
            spatial_change = h_out - h_ffn
            total_change = h_out - h_layer_in
            h = h_out

            diag.update(
                {
                    f"layer{pos}_module_index": torch.tensor(float(module_idx), device=x.device),
                    f"layer{pos}_ffn_change_ratio": ratio_norm(ffn_change, h_layer_in).detach(),
                    f"layer{pos}_ffn_input_output_cosine": cosine_mean(h_layer_in, h_ffn).detach(),
                    f"layer{pos}_spatial_change_ratio": ratio_norm(spatial_change, h_ffn).detach(),
                    f"layer{pos}_total_change_ratio": ratio_norm(total_change, h_layer_in).detach(),
                    f"layer{pos}_hidden_std": h.std(unbiased=False).detach(),
                }
            )
            for key, value in sp_diag.items():
                diag[f"layer{pos}_{key}"] = value

            if return_states:
                states["layer_inputs"].append(h_layer_in)
                states["h_ffn"].append(h_ffn)
                states["h_outputs"].append(h)
                states["ffn_delta"].append(ffn_change)
                states["spatial_delta"].append(spatial_change)
                states["total_delta"].append(total_change)
                states["spatial_parts"].append(sp_parts)
                states["module_indices"].append(module_idx)

            if verbose:
                tensor_stat(f"ffn_change[{pos}]", ffn_change)
                tensor_stat(f"spatial_change[{pos}]", spatial_change)
                tensor_stat(f"h_layer[{pos}]", h)

        delta = self.decoder(h)
        if self.use_last_residual:
            last = x_flow[:, -1, :].unsqueeze(-1)
            pred = last + delta
        else:
            last = torch.zeros_like(delta[:, :, :1])
            pred = delta

        diag.update(
            {
                "decoder_delta_std": delta.std(unbiased=False).detach(),
                "decoder_delta_abs_mean": delta.abs().mean().detach(),
                "decoder_delta_to_last_ratio": (
                    delta.norm(dim=-1) / (last.squeeze(-1).abs() + 1e-8)
                ).mean().detach(),
                "prediction_std": pred.std(unbiased=False).detach(),
            }
        )

        out = pred.permute(0, 2, 1).unsqueeze(-1)
        if verbose:
            tensor_stat("decoder_delta", delta)
            tensor_stat("prediction_normalized", pred)

        if return_states:
            states["final_hidden"] = h
            states["final_delta"] = delta
            states["prediction"] = out

        if return_diag and return_states:
            return out, diag, states
        if return_diag:
            return out, diag
        if return_states:
            return out, states
        return out

    @classmethod
    def from_config(cls, cfg):
        return cls(
            num_nodes=cfg.dataset.num_nodes,
            input_len=cfg.dataset.input_len,
            output_len=cfg.dataset.output_len,
            in_feat=cfg.dataset.in_feat,
            d_model=cfg.model.d_model,
            num_layers=cfg.model.num_layers,
            num_tod=cfg.dataset.num_tod,
            dropout=cfg.model.dropout,
            use_last_residual=cfg.model.use_last_residual,
            stable_init=cfg.model.stable_init,
            gate_sat_eps=cfg.diagnostics.gate_sat_eps,
            use_flow_projection=(cfg.dataset.loader.lower() == "pems"),
        )
