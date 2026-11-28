"""scripts/cluster/pack_runs.py: run-file parsing, SLURM time parsing and the
per-run lock that lets several SLURM jobs share one run file safely."""

import os
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'cluster'))

import pack_runs as pr  # noqa: E402


@pytest.fixture
def run(tmp_path, monkeypatch):
    r = pr.Run('4', '3d_fullres', '0', 'nnUNetTrainerPVM3D_S')
    monkeypatch.setattr(pr.Run, 'out_dir', lambda self: str(tmp_path / self.key))
    return r


def test_parse_slurm_time():
    assert pr.parse_slurm_time('1-02:30:00') == pytest.approx(26.5)
    assert pr.parse_slurm_time('02:00:36') == pytest.approx(2.01)
    assert pr.parse_slurm_time('45:00') == pytest.approx(0.75)
    assert pr.parse_slurm_time('UNLIMITED') is None
    assert pr.parse_slurm_time('') is None


def test_runfile_expands_folds_and_options(tmp_path, monkeypatch):
    monkeypatch.setenv('PVM3D_REPO', '/repo')
    f = tmp_path / 'r.txt'
    f.write_text('# c\n27 3d_fullres 0-2 nnUNetTrainer weight=2\n'
                 '220 3d_fullres 1,3 nnUNetTrainerSegMamba plans=nnUNetPlans_div16 venv=$PVM3D_REPO/.v  # tail\n')
    runs = pr.parse_runfile(str(f))
    assert [(r.dataset, r.fold, r.weight) for r in runs][:3] == [('27', '0', 2), ('27', '1', 2), ('27', '2', 2)]
    assert runs[3].plans == 'nnUNetPlans_div16' and runs[3].venv == '/repo/.v' and runs[4].fold == '3'


def test_lock_is_exclusive_and_released_by_owner_only(run, monkeypatch):
    assert pr.try_lock(run)
    assert pr.lock_owner(run) == pr.OWNER
    monkeypatch.setattr(pr, 'OWNER', 'otherhost:1:job9')   # a second packer
    assert not pr.try_lock(run)                            # live lock -> refused
    pr.release(run)                                        # not its lock -> no-op
    assert os.path.exists(pr.lock_path(run))


def test_stale_lock_is_taken_over(run, monkeypatch):
    assert pr.try_lock(run)
    old = time.time() - pr.STALE_S - 60
    os.utime(pr.lock_path(run), (old, old))               # owner died, no heartbeat
    assert pr.lock_owner(run) is None
    monkeypatch.setattr(pr, 'OWNER', 'otherhost:1:job9')
    assert pr.try_lock(run)
    assert open(pr.lock_path(run)).read() == 'otherhost:1:job9'
    assert not [f for f in os.listdir(os.path.dirname(pr.lock_path(run))) if '.stale.' in f]


def test_heartbeat_keeps_lock_fresh(run):
    assert pr.try_lock(run)
    old = time.time() - pr.STALE_S + 30
    os.utime(pr.lock_path(run), (old, old))
    pr.heartbeat(run)
    assert time.time() - os.path.getmtime(pr.lock_path(run)) < 5


def test_amos_modality_prefers_image_derived_map(tmp_path, monkeypatch):
    """amos_id 500 is listed as both CT and MR in the AMOS metadata, so the id rule
    cannot be trusted at the boundary; the map written by `verify` must win."""
    import json
    sys.path.insert(0, REPO)
    import pvm3d.nnunet_glue as g
    ds = tmp_path / 'Dataset219_AMOS2022_postChallenge_task2'
    ds.mkdir()
    (ds / 'modality.json').write_text(json.dumps({'amos_0500': 'CT', 'amos_0507': 'MRI', 'amos_0042': 'CT'}))
    monkeypatch.setenv('nnUNet_raw', str(tmp_path))
    monkeypatch.setattr(g, '_AMOS_MODALITY', None)
    assert not g.amos_is_mri('amos_0500') and g.amos_is_mri('amos_0507') and not g.amos_is_mri('amos_0042')
    with pytest.warns(UserWarning, match='id rule'):
        assert g.amos_is_mri('amos_0555')   # unmapped -> fallback, loudly


def test_runs_whose_dataset_appears_midjob_get_queued(tmp_path, monkeypatch):
    """A job started before LiTS/AMOS finish preprocessing must pick those runs up
    when their plans appear, instead of idling until the next submission."""
    import subprocess
    ready = {'4': True, '3': False}
    monkeypatch.setattr(pr.Run, 'has_data', lambda self: ready[self.dataset])
    monkeypatch.setattr(pr.Run, 'out_dir', lambda self: str(tmp_path / self.key))
    launched = []

    class FakeProc:
        pid = 0
        def poll(self):
            return 0
    def fake_popen(cmd, **kw):
        launched.append(cmd[1])
        ready['3'] = True            # LiTS finishes preprocessing while the first run trains
        (tmp_path / f'{cmd[1]}_{cmd[5]}_nnUNetPlans_3d_fullres_f{cmd[3]}' / 'validation').mkdir(parents=True)
        for f in ('checkpoint_final.pth', 'validation/summary.json'):
            (tmp_path / f'{cmd[1]}_{cmd[5]}_nnUNetPlans_3d_fullres_f{cmd[3]}' / f).write_text('{"foreground_mean": {"Dice": 0}}')
        return FakeProc()
    monkeypatch.setattr(subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(pr, 'POLL_S', 0)
    for v in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        monkeypatch.setenv(v, str(tmp_path))
    rf = tmp_path / 'runs.txt'
    rf.write_text('4 3d_fullres 0 nnUNetTrainerPVM3D_S_ref\n3 3d_fullres 0 nnUNetTrainerPVM3D_S_ref\n')
    monkeypatch.setattr(sys, 'argv', ['pack_runs.py', str(rf), '--capacity', '1', '--gpus', '0', '--cores', '4'])
    pr.main()
    assert launched == ['4', '3']


def test_diverged_run_is_terminal(run, monkeypatch):
    monkeypatch.setattr(pr.Run, 'has_data', lambda self: True)
    d = run.out_dir()
    os.makedirs(d)
    open(os.path.join(d, 'checkpoint_latest.pth'), 'w').close()
    assert run.state() == 'partial'
    open(os.path.join(d, 'diverged.json'), 'w').write('{}')
    assert run.state() == 'diverged' and run.state() in pr.TERMINAL


def _guarded(losses, patience=3):
    """A DivergenceGuardMixin on a stand-in trainer that records whether
    nnU-Net's own on_epoch_end (checkpointing) ran."""
    from pvm3d.nnunet_glue import DivergenceGuardMixin

    class Base:
        def on_epoch_end(self):
            self.base_called = True

    class Logger:
        def get_value(self, key, step):
            assert key == 'train_losses' and step is None
            return losses

    class T(DivergenceGuardMixin, Base):
        nan_patience = patience
        local_rank, fold, base_called = 0, 0, False
        logger = Logger()
        current_epoch = len(losses) - 1

        def print_to_log_file(self, *a):
            pass
    return T()


def test_divergence_guard(tmp_path):
    import json
    nan = float('nan')
    t = _guarded([1.0, 0.8, nan, 0.7, nan, nan])         # 2 non-finite in a row: tolerated
    t.output_folder = str(tmp_path)
    t.on_epoch_end()
    assert t.base_called and not os.listdir(tmp_path)
    t = _guarded([1.0, 0.8, 0.6, nan, float('inf'), nan])  # 3 in a row: stop before checkpointing
    t.output_folder = str(tmp_path)
    with pytest.raises(RuntimeError, match='diverged'):
        t.on_epoch_end()
    assert not t.base_called
    info = json.load(open(tmp_path / 'diverged.json'))
    assert info['first_nonfinite_epoch'] == 3 and info['last_finite_train_loss'] == 0.6 and info['epoch'] == 5


def _amos_fixture(tmp_path):
    import numpy as np
    import SimpleITK as sitk
    ds = tmp_path / 'Dataset219_AMOS2022_postChallenge_task2'
    (ds / 'imagesTr').mkdir(parents=True)
    rng = np.random.default_rng(0)
    for case, lo in (('amos_0001', -1024), ('amos_0500', -1024), ('amos_0507', 0), ('amos_0540', 0)):
        a = rng.integers(lo, lo + 1500, size=(6, 7, 8)).astype(np.int16)
        sitk.WriteImage(sitk.GetImageFromArray(a), str(ds / 'imagesTr' / f'{case}_0000.nii.gz'))
    return ds


def test_amos_modality_map_from_images(tmp_path):
    """The image-derived CT/MRI map (verify) on real NIfTI files, through the worker pool."""
    import json
    import convert_datasets as cd
    ds = _amos_fixture(tmp_path)
    m = cd.amos_modality_map(str(ds), n_proc=2)
    assert m == {'amos_0001': 'CT', 'amos_0500': 'CT', 'amos_0507': 'MRI', 'amos_0540': 'MRI'}
    assert json.load(open(ds / 'modality.json')) == m and not (ds / 'modality.json.tmp').exists()


def _die(path):
    os._exit(139)  # what a segfaulting worker looks like to the parent


def test_amos_modality_map_raises_if_a_worker_dies(tmp_path, monkeypatch):
    """A crashed worker must fail verify, not hang it (multiprocessing.Pool.map
    waited 12 h on the cluster)."""
    import multiprocessing
    from concurrent.futures.process import BrokenProcessPool
    import convert_datasets as cd
    if multiprocessing.get_start_method() != 'fork':
        pytest.skip('monkeypatched worker needs fork')
    ds = _amos_fixture(tmp_path)
    monkeypatch.setattr(cd, '_image_min', _die)
    with pytest.raises(BrokenProcessPool):
        cd.amos_modality_map(str(ds), n_proc=2)
    assert not (ds / 'modality.json').exists()
