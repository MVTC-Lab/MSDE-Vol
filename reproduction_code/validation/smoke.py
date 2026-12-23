"""Release isolation/state/synthetic checks, never actual financial inference."""

import ast
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = str(ROOT.parent / "TB-main")
sys.dont_write_bytecode = True
sys.path = [str(ROOT)] + [p for p in sys.path if p and not str(p).startswith(ORIGINAL)]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name == ORIGINAL or name.startswith(ORIGINAL + "/"):
            raise RuntimeError("attempted original-tree read: " + name)
        if name.startswith(str(ROOT / "data") + "/") and name.endswith(".csv"):
            raise RuntimeError("validation may not read actual financial CSVs: " + name)


sys.addaudithook(audit)


def main():
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    from models.MSDE_Vol import PaperMSDEVol as PortableAllH, VERSION
    from tools.release_runtime import read
    from internal.scripts.msde_crypto_full_expert_runtime import FrozenCryptoExperts as OriginalExperts
    from internal.scripts import msde_crypto_h1_bounded_readout as basis_core
    from internal.scripts import msde_crypto_hc_state_finite as finite
    from internal.scripts import msde_crypto_context_interaction as context

    # Import the selectors, including the dependencies used after plan-only mode.
    from internal.scripts.formal65_external_completion import select_neural
    from internal.scripts.h22_m2_seed_replication import select_core
    from internal.scripts.h22_native_coordinates import Budget

    assert callable(select_core) and callable(select_neural) and callable(Budget)
    from paper_release import load_model

    factory = load_model
    public_factory_checked = load_model.__module__ == "models.MSDE_Vol"
    started = time.time()
    checks, init_count, synthetic_groups, max_abs = 0, 0, 0, 0.0
    allowed = [False]

    def forbid(module, inputs):
        if not allowed[0]:
            raise AssertionError("state initialization must not execute neural forward")

    handle = torch.nn.modules.module.register_module_forward_pre_hook(forbid)
    try:
        for h in ("H1", "H5_POINT", "H22_POINT"):
            for seed in (2026, 2027, 2028):
                model = factory(h, seed, role="VAL")
                d = model.diagnostics()
                assert d["version"] == VERSION and d["base_data_bundles_loaded"] == 0
                assert not d["crypto_bundle_loaded"] and not d["source_counts"]
                init_count += 1
                checks += 4
                from models.MSDE_Vol import CN, US, centered_clock
                from training.eligibility import apply_fit_cutoff
                from copy import deepcopy

                for co in model.plan["horizons"][h]["cohorts"]:
                    apply_fit_cutoff(deepcopy(co), h)
                us, cn = model.equities[US], model.equities[CN]
                assert len(us.state["beta"]) == 15 and np.isfinite(us.state["reversion"])
                assert all(e.dle.net.decomposition is model.experts.decomposition for e in (us, cn))
                if h == "H22_POINT":
                    assert us.bo["epoch"] == cn.bo["epoch"] == 19
                    assert model.experts.bounded["epoch"] == 20
                x = np.arange(240, dtype=float).reshape(20, 2, 6) / 120 - 1
                valid = np.ones((20, 2), dtype=bool)
                valid[:2, 0] = False
                centered = centered_clock(x, valid)
                assert not centered[~valid].any() and abs(centered).max() <= 1
                np.testing.assert_allclose(centered.sum(axis=0), 0, atol=1e-12)
                checks += 4
                # Keys come only from declared metadata. The numerical windows below
                # are generated from TRAIN moments, not read from any data row.
                co = next(
                    c
                    for c in model.plan["horizons"][h]["cohorts"]
                    if set(c["evaluation_assets"]) == set(finite.ASSETS)
                )
                q = [dict(asset=a, row_index=int(co["VAL_indices"][a][0])) for a in finite.ASSETS]
                stats = model.experts.c0.stats

                class ArtificialBundle:
                    def __init__(self):
                        self.assets, self.windows = {}, {}
                        for row in q:
                            a, ix = row["asset"], row["row_index"]
                            mean = np.asarray(stats[a]["feature_mean"], np.float32)
                            sd = np.asarray(stats[a]["feature_std"], np.float32)
                            raw = np.tile(mean, (96, 1))
                            raw[:, 14] += 0.01 * sd[14] * np.sin(np.linspace(0.0, 2.0, 96))
                            raw[:, 13] = max(abs(float(mean[13])), 1e-20)
                            self.windows[a] = raw
                            current = np.tile(raw[-1], (ix + 1, 1))
                            self.assets[a] = SimpleNamespace(
                                indices={"VAL": [ix]}, dataset=SimpleNamespace(data_x=current)
                            )

                    def batch(self, a, indices):
                        return np.stack([self.windows[a] for _ in indices]).astype(np.float32)

                fake = ArtificialBundle()
                allowed[0] = True
                try:
                    binding = model.index["crypto_all_h"][h + "/seed" + str(seed)]
                    qualification = read(ROOT / model.index["qualified_hc_pairs_B"]["path"])
                    with patch("internal.scripts.fixed65_models.load_bundle", return_value=fake):
                        reference = OriginalExperts(
                            ROOT,
                            binding["source_task"],
                            model.plan,
                            qualification,
                            allowed_roles=("TRAIN", "VAL"),
                        )
                    model.experts.bundle._loaded = fake
                    ref = reference.extract(q, role="VAL")
                    got = model.experts.extract(q, role="VAL")
                    for field in ("K", "hc", "c0", "dle", "bounded", "hq"):
                        error = float(np.max(abs(ref[field] - got[field])))
                        max_abs = max(max_abs, error)
                        assert error == 0.0, (h, seed, field, error)
                        checks += 1
                    histories = {
                        a: fake.batch(a, [q[i]["row_index"]])[:, :, 14].astype(float)
                        for i, a in enumerate(finite.ASSETS)
                    }
                    feature = basis_core.basis(reference.bounded, histories)
                    basis = np.concatenate([feature[a] for a in finite.ASSETS])
                    packet = dict(
                        asset=np.asarray(finite.ASSETS),
                        K=ref["K"],
                        hc=ref["hc"],
                        asset_scale=np.asarray(binding["asset_scales"]),
                    )
                    expected = finite.predict(
                        packet, basis, model.crypto.pre, model.crypto.direction, model.crypto.amplitude
                    )
                    actual = np.asarray(model.predict(q))
                    error = float(np.max(abs(actual - expected)))
                    max_abs = max(max_abs, error)
                    assert error == 0.0, error
                    if h == "H1":
                        assert float(np.max(abs(actual - ref["K"]))) > 1e-12
                    checks += 1
                    assert model.experts.private.net.decomposition is model.experts.decomposition
                    assert model.experts.dle.net.decomposition is model.experts.decomposition
                    checks += 2
                    synthetic_groups += 1
                finally:
                    allowed[0] = False
                # Test the public API's guards without evaluating a real query.
                try:
                    model.predict([dict(q[0], target=0.0)])
                    raise AssertionError("target input accepted")
                except ValueError:
                    checks += 1
                try:
                    PortableAllH(h, seed, role="TEST")
                    raise AssertionError("implicit TEST accepted")
                except PermissionError:
                    checks += 1
                del model
    finally:
        handle.remove()
    # Restore one actual selected state for each baseline without constructing any dataset.
    from baselines.paper_models import MODELS, restore_adapter
    from tools.release_runtime import checked
    from tools.weights import weights_dir

    bindings = read(ROOT / "configs/baselines.json")["bindings"]
    for baseline in MODELS:
        item = next(
            v
            for v in bindings.values()
            if v["model"] == baseline and v["horizon"] == "H1" and v["seed"] == 2026
        )
        bundle = SimpleNamespace(horizon="H1", assets={item["asset"]: None})
        restored = restore_adapter(
            bundle, baseline, 2026, checked(item["state"], weights_dir(ROOT)).read_bytes()
        )
        checks += 1
        del restored
    # Ensure the only production method alteration is the documented lazy IO.
    before = ast.parse((ROOT / "internal/scripts/msde_crypto_full_expert_runtime.py").read_text())
    after = ast.parse((ROOT / "models/MSDE_Vol.py").read_text())

    def extract(tree):
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FrozenCryptoExperts"
        )
        return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "extract")

    assert ast.dump(extract(before), include_attributes=False) == ast.dump(
        extract(after), include_attributes=False
    )
    assert public_factory_checked and init_count == synthetic_groups == 9
    report = dict(
        status="PASS_PORTABLE_STATES_AND_SYNTHETIC_PATHS",
        version=VERSION,
        checks=checks,
        public_initializers=init_count,
        synthetic_groups=synthetic_groups,
        synthetic_max_abs_difference=max_abs,
        original_research_tree_access_blocked=True,
        active_public_factory_checked=public_factory_checked,
        actual_financial_CSV_access_blocked=True,
        actual_financial_forward_rows=0,
        new_TEST_scoring=0,
        new_fits=0,
        full_financial_reproduction=False,
        scopes="State restore, unchanged native formulas and artificial windows around TRAIN moments only",
        seconds=time.time() - started,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
