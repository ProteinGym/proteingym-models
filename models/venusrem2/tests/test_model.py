"""Check the packaging and adapter without weights or network access."""

import csv
from pathlib import Path

import pytest
from evedesign.proteingym import import_class, resolve_model_class, seqs_to_instances
from evedesign.sequence import Sequence, Sequences
from evedesign.system import Protein, System
from proteingym.base.model import ModelCard

from proteingym.models.venusrem2 import model


def test_card():
    card = ModelCard.from_path(Path(__file__).parents[1] / "README.md")
    assert card.name == "venusrem2"
    assert card.tags == ["zero-shot"]
    assert card.hyper_parameters["device"] == "cpu"
    cls = import_class(resolve_model_class(card))
    assert isinstance(cls(**card.hyper_parameters), model.VenusREM2)


class FileStub:
    def chains(self):
        return ["A"]

    def to_file(self, file, format):
        assert format == "pdb"
        Path(file).write_text("REMARK adapter unit test\n")


def _system():
    alignment = Sequences(
        seqs=[Sequence(seq="ACD"), Sequence(seq="A-D")],
        aligned=True,
        type="protein",
        format="a3m",
    )
    return System([
        Protein(rep="ACD", first_index=1, sequences=alignment, structures={"stub": FileStub()})
    ])


def test_run_once_and_keep_order(monkeypatch):
    seen = []

    def fake_cli(work):
        seen.append(work)
        assert (work / "aa_seq/input.fasta").read_text() == ">input\nACD\n"
        assert (work / "pdb/input.pdb").exists()
        assert (work / "msa/input.a2m").read_text().splitlines()[1::2] == ["ACD", "A-D"]
        with (work / "substitutions/input.csv").open() as fp:
            rows = list(csv.reader(fp))
        assert rows == [["mutant"], ["A1A"], ["D3E"], ["A1G:D3E"], ["D3E"]]
        (work / "results").mkdir()
        with (work / "results/input.csv").open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["mutant", "VenusREM2"])
            for label, dummy in zip(rows[1:], [0, 1, 2, 1], strict=True):
                writer.writerow([*label, dummy])

    monkeypatch.setattr(model, "_run", fake_cli)
    adapter = model.VenusREM2().build(_system())
    assert adapter.score([]) == []
    instances = seqs_to_instances(["ACD", "ACE", "GCE", "ACE"])
    result = adapter.score(instances)
    assert [r.score for r in result] == [0, 1, 2, 1]
    assert all(r.score is None for r in instances)
    assert len(seen) == 1 and not seen[0].exists()


def test_reject_training_data_and_missing_inputs():
    system = _system()
    assert not model.VenusREM2.can_model(system, data=object())[0]
    assert not model.VenusREM2.can_model([])[0]
    system[0].structures = {}
    assert not model.VenusREM2.can_model(system)[0]
    with pytest.raises(ValueError):
        model.VenusREM2(device="cuda")


@pytest.mark.parametrize(
    "data",
    [
        "mutant,other\nx,1\n",
        "mutant,VenusREM2\nx,nan\n",
        "mutant,VenusREM2\nx,inf\n",
        "mutant,VenusREM2\ny,1\n",
        "mutant,VenusREM2\n",
        "mutant,VenusREM2\nx,1\nx,2\n",
    ],
)
def test_check_output_before_returning(tmp_path, data):
    csv_path = tmp_path / "output.csv"
    csv_path.write_text(data)
    with pytest.raises(ValueError):
        model._read_results(csv_path, ["x"])


def test_cli_is_local_and_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        model._run(tmp_path)
    script = tmp_path / "upstream/venusrem2/compute_fitness.py"
    script.parent.mkdir(parents=True)
    script.touch()
    for size in model.CHECKPOINTS:
        (tmp_path / "data" / f"ProSST-{size}").mkdir(parents=True)

    def check_command(args, **options):
        assert options["check"] and options["cwd"] == tmp_path
        assert options["env"]["HF_HUB_OFFLINE"] == "1"
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        paths = args[args.index("--model_name") + 1 :]
        assert len(paths) == 6 and all(Path(p).is_dir() for p in paths)

    monkeypatch.setattr(model.subprocess, "run", check_command)
    model._run(tmp_path)
