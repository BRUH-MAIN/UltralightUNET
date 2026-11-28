"""ConvPVM trainers (pvm3d/hybrid.py): TinyUNet_matchS's conv backbone plus
residual PVM blocks at the deep stages, total parameters matched to the same
target as TinyUNet_matchS (PVM-3D-S's inference parameter count).

    nnUNetTrainerConvPVM_S             mixer = Mamba (native init)
    nnUNetTrainerConvPVM_S_convMixer   mixer = depthwise conv   (is it Mamba, or any mixer?)
    nnUNetTrainerConvPVM_S_identity    mixer = none (LN + proj) (is it the block, or the mixing?)

The plain control is nnUNetTrainerTinyUNet_matchS (already trained in S1).
Everything else is nnU-Net's default recipe, as for every other trainer.
"""

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer  # noqa: E402

from pvm3d.hybrid import build_conv_pvm_matched  # noqa: E402
from pvm3d.nnunet_glue import (DivergenceGuardMixin, FrequentCheckpointMixin, NoCompileMixin,  # noqa: E402
                               SmokeMixin, build_pvm_from_plans, count_inference_params, unwrap)
from pvm3d.nnunet_trainers.trainers_pvm3d import nnUNetTrainerPVM3D_S  # noqa: E402


def matched_target(configuration_manager, nin, nout):
    """PVM-3D-S's inference parameter count on these plans: the budget TinyUNet_matchS
    is matched to (its MATCH, Final_S, currently equals PVM3D_S). Pinned to PVM3D_S so a
    later FINAL_DESIGN change cannot silently resize ConvPVM."""
    ref = build_pvm_from_plans({**nnUNetTrainerPVM3D_S.PVM, 'mamba_impl': 'pytorch'}, configuration_manager,
                               nin, nout, enable_deep_supervision=False)
    return count_inference_params(ref)


class nnUNetTrainerConvPVM(DivergenceGuardMixin, FrequentCheckpointMixin, NoCompileMixin, nnUNetTrainer):
    HYBRID = dict(mixer='mamba', n_pvm_enc=3, n_pvm_dec=2, d_state=16, expand=2, scan='raster', n_branches=4)

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        target = matched_target(configuration_manager, num_input_channels, num_output_channels)
        return build_conv_pvm_matched(target, cls.HYBRID, configuration_manager, num_input_channels,
                                      num_output_channels, enable_deep_supervision)

    def on_train_start(self):
        """Same resume guard as the PVM-3D trainers: refuse to continue a run whose
        definition changed (pvm_config.json)."""
        from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json, save_json
        if not self.was_initialized:  # fresh run: the network is built here (nnU-Net would do it next)
            self.initialize()
        cfg = {**self.HYBRID, 'num_epochs': self.num_epochs,
               'features_per_stage': [int(c) for c in unwrap(self.network).encoder.output_channels]}
        f = join(self.output_folder, 'pvm_config.json')
        if isfile(f) and load_json(f) != cfg:
            raise RuntimeError(f'{f} records {load_json(f)} but {type(self).__name__} now builds {cfg}. '
                               'The trainer definition changed after this run started -- use a new trainer name.')
        save_json(cfg, f)
        super().on_train_start()


class nnUNetTrainerConvPVM_S(nnUNetTrainerConvPVM):
    """ConvPVM, Mamba mixer (native init), raster scan."""


class nnUNetTrainerConvPVM_S_convMixer(nnUNetTrainerConvPVM):
    """ConvPVM with the depthwise-conv mixer in place of Mamba."""
    HYBRID = {**nnUNetTrainerConvPVM.HYBRID, 'mixer': 'conv'}


class nnUNetTrainerConvPVM_S_identity(nnUNetTrainerConvPVM):
    """ConvPVM with no token mixer: each block is LN + linear projection only."""
    HYBRID = {**nnUNetTrainerConvPVM.HYBRID, 'mixer': 'identity'}


class nnUNetTrainerConvPVM_S_smoke(SmokeMixin, nnUNetTrainerConvPVM_S):
    pass

