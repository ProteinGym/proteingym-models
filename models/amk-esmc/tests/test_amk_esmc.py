"""Offline tests. The integration test builds its own tiny random checkpoint."""

import numpy as np
import pytest
import torch
from evedesign.dataset import LabeledInstanceDataset
from evedesign.proteingym import seqs_to_instances
from evedesign.system import Protein, System
from scipy.stats import spearmanr
from transformers import EsmcConfig, EsmcForMaskedLM, EsmcTokenizer

from proteingym.models.amk_esmc.features import _delta
from proteingym.models.amk_esmc.kernel import RIDGES, Features, Readout
from proteingym.models.amk_esmc.model import AMKESMC
from proteingym.models.amk_esmc.msa import AA, covariates, profile


def _direct(train, test, labels, ridge):
    """Independent pairwise calculation with training-only normalization."""

    def gram(other):
        result = []
        for row in range(len(other.main)):
            values = []
            for col in range(len(train.main)):
                parts = [
                    float(other.source[row] == train.source[col]),
                    float(other.destination[row] == train.destination[col]),
                ]
                for key in ("main", "side"):
                    x = getattr(train, key)
                    sd = x.std(axis=0)
                    active = sd > 0
                    delta = (getattr(other, key)[row] - x[col])[active] / sd[active]
                    parts.append(np.exp(-0.5 * (delta @ delta) / x.shape[1]))
                values.append(np.mean(parts))
            result.append(values)
        return np.array(result)

    y = labels - labels.mean()
    weights = np.linalg.solve(gram(train) + ridge * np.eye(len(y)), y)
    return labels.mean() + gram(test) @ weights


def test_nested_selection_and_prediction():
    rng = np.random.default_rng(377)
    x = Features(
        rng.normal(size=(11, 3)),
        rng.normal(size=(11, 2)),
        np.array(list("ABCABCAABCD")),
        np.array(list("BBCAAABBBCD")),
    )
    x.main[:10, 0] = 1.0  # this column changes only outside training
    labels = rng.normal(size=10)
    train = x.take(slice(10))
    pool = np.empty((10, len(RIDGES)))
    for val in np.array_split(np.random.default_rng(42).permutation(10), 4):
        fit = np.setdiff1d(np.arange(10), val)
        for j, ridge in enumerate(RIDGES):
            pool[val, j] = _direct(x.take(fit), x.take(val), labels[fit], ridge)
    corr = [spearmanr(labels, col).statistic for col in pool.T]
    best = max(r for r, c in zip(RIDGES, corr) if c >= max(corr) - 1e-6)
    model = Readout(train, labels, 42)
    assert model.ridge == best
    np.testing.assert_allclose(
        model.predict(x), _direct(train, x, labels, best), rtol=1e-8, atol=1e-9
    )


def test_small_and_constant_data():
    x = Features(
        np.zeros((2, 3)), np.ones((2, 2)), np.array(["A", "A"]), np.array(["B", "B"])
    )
    fit = Readout(x, [3, 3], 42)
    np.testing.assert_allclose(fit.predict(x), 3)
    assert fit.ridge == 0.1
    with pytest.raises(ValueError, match="finite"):
        Readout(x, [1, np.nan], 42)


def test_profile_alignment_and_missing_sites():
    assert not profile("ACD", []).any()
    assert not profile("ACDACD", ["ACD", "ACC"]).any()
    p = profile("MACDE", ["AcDE", "ADE", "ADD", "AcDE"])
    assert not p[:1].any()
    assert not p[2].any()
    assert not covariates(p[2], "C", "D").any()
    assert p[4, AA.index("D")] == pytest.approx(0.5)
    np.testing.assert_allclose(p[4, 20:], [2, 1, np.log(2)])
    np.testing.assert_allclose(covariates(p[4], "E", "D")[:4], 0)
    with pytest.raises(ValueError, match="match-column"):
        profile("ACD", ["ACD", "AD"])


def test_delta_reference_site_and_clipped_window():
    wt = torch.arange(22).reshape(11, 2).float()
    variant = wt.clone()
    variant[0] += 9
    vector = _delta(wt, variant, [0]).reshape(9, 2)
    np.testing.assert_allclose(vector[2], 9 / 11, atol=1e-6)
    np.testing.assert_allclose(vector[5], 9)
    np.testing.assert_allclose(vector[8], 1)


def test_runner_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        config = EsmcConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
        )
        EsmcForMaskedLM(config).save_pretrained(tmp_path)
        EsmcTokenizer().save_pretrained(tmp_path)
    model = AMKESMC(str(tmp_path), batch_size=3)
    system = System([Protein(rep="ACDEF", first_index=1)])
    examples = seqs_to_instances(["ACDEF", "ACEEG", "ACDDF", "AGDEF", "ICDEF", "ACEFF"])
    labels = [0.0, None, -0.3, 0.2, 0.9, 0.15]
    data = LabeledInstanceDataset(instances=examples, labels={"charge": labels})
    with pytest.raises(ValueError, match="build"):
        model.score(examples)
    assert model.build(system, data=data) is model
    assert len(model.readout.alpha) == 5
    result = model.score(examples + [examples[1]])
    assert all(np.isfinite(instance.score) for instance in result)
    assert result[-1].score == result[1].score
    assert all(a is not b for a, b in zip(examples, result))
    assert [s.score for s in examples] == [None] * len(examples)
    assert model.score([]) == []
    assert model.score([examples[1]])[0].score == pytest.approx(result[1].score)
    with pytest.raises(ValueError):
        model.score(seqs_to_instances(["ACDE"]))
    with pytest.raises(ValueError, match="No labeled"):
        model.build(
            system, LabeledInstanceDataset(instances=examples, labels={"y": [None] * 6})
        )
