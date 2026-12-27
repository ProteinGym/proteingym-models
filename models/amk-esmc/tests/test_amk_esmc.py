"""Offline tests. The integration test builds its own tiny random checkpoint."""

import numpy as np
import pytest
import torch
from evedesign.dataset import LabeledInstanceDataset
from evedesign.proteingym import seqs_to_instances
from evedesign.system import Protein, System
from scipy.stats import norm
from transformers import EsmcConfig, EsmcForMaskedLM, EsmcTokenizer

from proteingym.models.amk_esmc.features import _delta
from proteingym.models.amk_esmc.kernel import Features, Readout, _kernel
from proteingym.models.amk_esmc.model import AMKESMC


def _direct(train, test, labels):
    """Independent small dense solve using explicit distances and a linear fit."""

    def gram(other):
        result = []
        for row in range(len(other.main)):
            values = []
            for col in range(len(train.main)):
                parts = []
                for key, width in (("main", train.main.shape[1]), ("llr", 9)):
                    x = getattr(train, key)
                    sd = x.std(axis=0)
                    active = sd > 0
                    delta = (getattr(other, key)[row] - x[col])[active] / sd[active]
                    parts.append(np.exp(-0.5 * (delta @ delta) / width))
                values.append(sum(parts) / 4.0)
            result.append(values)
        return np.array(result)

    order = np.argsort(np.argsort(labels, kind="stable"), kind="stable")
    z = norm.ppf((order + 0.5) / len(labels))
    design = np.column_stack((np.ones(len(z)), train.llr[:, 0]))
    coef = np.linalg.lstsq(design, z, rcond=None)[0]
    weights = np.linalg.solve(gram(train) + 0.1 * np.eye(len(z)), z - design @ coef)
    return coef[0] + coef[1] * test.llr[:, 0] + gram(test) @ weights


def test_rank_readout_and_fitted_values():
    rng = np.random.default_rng(377)
    x = Features(rng.normal(size=(11, 3)), rng.normal(size=(11, 1)))
    x.main[:10, 0] = 1.0  # this column changes only outside training
    labels = rng.normal(size=10)
    labels[2] = labels[3]  # exercise the archived stable order for ties
    train = x.take(slice(10))
    model = Readout(train, labels)
    expected = _direct(train, x, labels)
    np.testing.assert_allclose(model.predict(x), expected, atol=3e-6)
    np.testing.assert_allclose(model.fitted, expected[:10], atol=3e-6)
    # Test-batch composition must not change any training statistic.
    one = model.predict(x.take([10]))
    np.testing.assert_allclose(one, expected[10:], atol=3e-6)
    np.testing.assert_allclose(
        Readout(train, np.exp(labels)).predict(x), expected, atol=3e-6
    )


def test_small_and_constant_data():
    x = Features(np.zeros((2, 3)), np.ones((2, 1)))
    np.testing.assert_allclose(Readout(x, [3, 3]).predict(x), 0)
    assert np.isfinite(Readout(x, [0, 1]).predict(x)).all()
    one = x.take([0])
    np.testing.assert_allclose(Readout(one, [2]).predict(one), 0)
    with pytest.raises(ValueError, match="finite"):
        Readout(x, [1, np.nan])
    with pytest.raises(ValueError, match="finite"):
        Readout(x, [1])
    with pytest.raises(ValueError, match="matching rows"):
        Readout(Features(x.main, one.llr), [1, 2])
    with pytest.raises(ValueError, match="finite features"):
        Readout(Features(x.main, np.full((2, 1), np.inf)), [1, 2])


def test_streamed_fit_uses_all_training_rows(monkeypatch):
    rng = np.random.default_rng(1205)
    x = Features(rng.normal(size=(19, 5)), rng.normal(size=(19, 1)))
    labels = rng.normal(size=19)
    monkeypatch.setattr(Readout, "dense_limit", 12)
    monkeypatch.setattr(Readout, "landmarks", 6)
    fit = Readout(x, labels)
    chosen = np.random.default_rng(42).choice(19, 6, replace=False)
    gram = np.zeros((19, 6))
    for a, width in ((x.main, x.main.shape[1]), (x.llr, 9)):
        d = (a[:, None, :] - a[chosen]) / a.std(axis=0)
        gram += np.exp(-0.5 * np.sum(d**2, axis=2) / width) / 4
    z = norm.ppf((np.argsort(np.argsort(labels)) + 0.5) / len(labels))
    design = np.column_stack((np.ones(len(z)), x.llr[:, 0]))
    trend = design @ np.linalg.lstsq(design, z, rcond=None)[0]
    lhs = gram.T @ gram + 0.1 * gram[chosen] + 1e-6 * np.eye(6)
    coef = np.linalg.solve(lhs, gram.T @ (z - trend))
    np.testing.assert_allclose(fit.predict(x), trend + gram @ coef, atol=5e-6)
    np.testing.assert_allclose(fit.fitted, fit.predict(x), atol=2e-6)


def test_single_llr_retains_original_distance_scale():
    # A separation of 3 in the standardized scalar gives exp(-1/2).
    left = (torch.zeros((1, 4)), torch.zeros((1, 1)))
    right = (torch.zeros((1, 4)), torch.tensor([[3.0]]))
    assert _kernel(left, right).item() == pytest.approx((1 + np.exp(-0.5)) / 4)


def test_rejects_extra_columns():
    with pytest.raises(ValueError, match="one LLR"):
        Readout(Features(np.zeros((2, 4)), np.ones((2, 9))), [1, 2])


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
    get_attribute = Protein.__getattribute__

    def reference_only(protein, name):
        if name == "sequences":
            raise AssertionError("Only the reference sequence is available")
        return get_attribute(protein, name)

    monkeypatch.setattr(Protein, "__getattribute__", reference_only)
    assert model.required_entity_attributes == model.optional_entity_attributes == []
    assert model.build(system, data=data) is model
    assert model.readout.train[1].shape == (5, 1)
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
