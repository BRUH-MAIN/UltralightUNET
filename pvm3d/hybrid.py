"""ConvPVM: the parameter-matched plain nnU-Net with residual PVM blocks added.

Motivation (S1 results, docs/HANDOFF.md): a plain nnU-Net shrunk to PVM-3D-S's
parameter count beats every PVM-3D variant, and inside PVM-3D a depthwise conv
does as well as Mamba. PVM-3D *replaces* conv blocks with PVM layers. ConvPVM
instead *adds* a token mixer to a strong conv backbone:

    stage output  x  ->  x + PVMLayer3D(x)        (pre-norm residual block)

after the deepest ``n_pvm_enc`` encoder stages and the deepest ``n_pvm_dec``
decoder stages. With mixer = mamba / conv / identity and the total parameter
count matched to the same target as TinyUNet_matchS, the four-way comparison
TinyUNet vs ConvPVM-{identity, conv, mamba} isolates whether a token mixer, and
Mamba specifically, adds anything on top of a conv U-Net. The three ConvPVM
variants share one backbone (matched for the Mamba variant) and differ only in
the mixer.

Mamba keeps mamba_ssm's own (native) init: the UltraLight init leaves its memory
at the initial ~1.4 tokens and its output near zero in most layers (S1 knockout).
"""

from copy import deepcopy

import numpy as np
from torch import nn

from pvm3d.network import PVMLayer3D


class PVMResBlock3D(nn.Module):
    def __init__(self, channels, mixer='mamba', d_state=16, expand=2, scan='raster', n_branches=4,
                 mamba_impl='mamba_ssm'):
        super().__init__()
        self.pvm = PVMLayer3D(channels, channels, d_state=d_state, expand=expand, scan=scan,
                              n_branches=n_branches, mixer=mixer, mamba_impl=mamba_impl)

    def forward(self, x):
        return x + self.pvm(x)


def pvm_stage_indices(n_stages, n_pvm_enc, n_pvm_dec):
    """Encoder stages that get a block, and the encoder stage whose width each
    decoder block uses (decoder stage s works at encoder resolution n-2-s)."""
    n_enc = min(n_pvm_enc, n_stages - 1)          # never at full resolution
    n_dec = min(n_pvm_dec, n_stages - 1)
    enc = list(range(n_stages - n_enc, n_stages))
    dec_widths = [n_stages - 2 - s for s in range(n_dec)]
    return enc, dec_widths


def add_pvm_blocks(net, cfg):
    """In place: wrap the chosen PlainConvUNet stages as Sequential(stage, block).
    The decoder holds a reference to the same encoder object, so skips carry the
    PVM-augmented features."""
    enc = net.encoder
    n = len(enc.stages)
    enc_idx, dec_w = pvm_stage_indices(n, cfg['n_pvm_enc'], cfg['n_pvm_dec'])

    def block(ch):
        return PVMResBlock3D(ch, mixer=cfg['mixer'], d_state=cfg['d_state'], expand=cfg['expand'],
                             scan=cfg['scan'], n_branches=cfg['n_branches'],
                             mamba_impl=cfg.get('mamba_impl', 'mamba_ssm'))
    for i in enc_idx:
        enc.stages[i] = nn.Sequential(enc.stages[i], block(enc.output_channels[i]))
    for s, w in enumerate(dec_w):
        net.decoder.stages[s] = nn.Sequential(net.decoder.stages[s], block(enc.output_channels[w]))
    return net


def _build(feats, cfg, configuration_manager, nin, nout, deep_supervision, allow_init):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    ak = deepcopy(configuration_manager.network_arch_init_kwargs)
    net = get_network_from_plans(configuration_manager.network_arch_class_name, {**ak, 'features_per_stage': feats},
                                 configuration_manager.network_arch_init_kwargs_req_import, nin, nout,
                                 allow_init=allow_init, deep_supervision=deep_supervision)
    # blocks are added after nnU-Net's He init, so Mamba keeps its native init
    return add_pvm_blocks(net, cfg)


def conv_pvm_features(target_params, cfg, configuration_manager, nin, nout, max_base=32.0, step=0.125):
    """Per-stage widths: nnU-Net's width ratios x a fractional base, the stages
    carrying a PVM block rounded to a multiple of n_branches, base chosen to
    minimise |inference params (conv + PVM blocks) - target|. Pure function of
    the plans and cfg, so inference rebuilds the identical network. Counted with
    the PyTorch Mamba (same parameters as mamba_ssm; tested)."""
    from pvm3d.nnunet_glue import count_inference_params
    default = configuration_manager.network_arch_init_kwargs['features_per_stage']
    n = len(default)
    enc_idx, dec_w = pvm_stage_indices(n, cfg['n_pvm_enc'], cfg['n_pvm_dec'])
    pvm_idx = set(enc_idx) | set(dec_w)
    q = cfg['n_branches']
    ratios = [f / default[0] for f in default]
    count_cfg = {**cfg, 'mamba_impl': 'pytorch'}
    pvm_sorted = sorted(pvm_idx)
    best, tried = None, set()
    for base in np.arange(1.0, max_base + step, step):
        # each PVM-stage width independently rounded down or up to a multiple of q: at these
        # tiny widths a single rounding rule moves the count in ~25% jumps
        lo = [max(q, q * int(np.floor(base * ratios[i] / q))) for i in pvm_sorted]
        p_base = None
        for mask in range(2 ** len(pvm_sorted)):
            w = {i: lo[k] + (q if mask >> k & 1 else 0) for k, i in enumerate(pvm_sorted)}
            feats = tuple(w[i] if i in w else max(1, int(round(base * r))) for i, r in enumerate(ratios))
            if feats in tried:
                continue
            tried.add(feats)
            p = count_inference_params(_build(list(feats), count_cfg, configuration_manager, nin, nout, False, False))
            p_base = p if p_base is None else min(p_base, p)
            if best is None or abs(p - target_params) < abs(best[1] - target_params) or \
                    (abs(p - target_params) == abs(best[1] - target_params) and feats < tuple(best[0])):
                best = (list(feats), p, base)
        if p_base is not None and p_base > 2 * target_params:
            break
    # fine pass: nudge the non-PVM stages by at most one channel around the width the base
    # implies (never below 2 unless the base implies 1), while that brings the count closer to
    # the target. Bounded so the backbone keeps TinyUNet's shape -- an unbounded search
    # collapses the full-resolution stage to 1 channel to buy deep-stage parameters.
    feats, p_best, base = list(best[0]), best[1], best[2]
    implied = [max(1, int(round(base * r))) for r in ratios]
    bounds = {i: (max(min(2, implied[i]), implied[i] - 1), implied[i] + 1) for i in range(n) if i not in pvm_idx}
    improved = True
    while improved:
        improved = False
        for i in range(n):
            if i in pvm_idx:
                continue
            for d in (-1, 1):
                cand = feats.copy()
                cand[i] += d
                if not bounds[i][0] <= cand[i] <= bounds[i][1]:
                    continue
                p = count_inference_params(_build(cand, count_cfg, configuration_manager, nin, nout, False, False))
                if abs(p - target_params) < abs(p_best - target_params):
                    feats, p_best, improved = cand, p, True
    return feats


def build_conv_pvm_matched(target_params, cfg, configuration_manager, nin, nout, enable_deep_supervision=True):
    """The backbone widths are matched for the *Mamba* variant and shared by the
    conv / identity variants, so the three differ only in the mixer (their exact
    parameter counts differ slightly and are reported, not re-matched; re-matching
    gave them differently shaped backbones on the ~33k-param Hippocampus budget)."""
    feats = conv_pvm_features(target_params, {**cfg, 'mixer': 'mamba'}, configuration_manager, nin, nout)
    return _build(feats, cfg, configuration_manager, nin, nout, enable_deep_supervision, True)
