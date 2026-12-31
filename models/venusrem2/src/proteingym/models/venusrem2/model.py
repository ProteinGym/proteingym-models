"""File adapter for the original submission by tyang816 (ProteinGym #121).

The implementation at bce58e4 is installed unmodified by fetch_assets.py.
Only the runner's inputs are serialized. No experimental labels are exported.
"""

import csv
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Self, Sequence

import numpy as np
from evedesign.model import BaseModel, Scorer, assign_scores_to_instances
from evedesign.system import System, SystemInstance
from evedesign.types import StatusCallback
from evedesign.utils import ensure_sequence, status_done, status_start


ROOT = Path("/opt/program")
CHECKPOINTS = (20, 128, 512, 1024, 2048, 4096)


def _label(reference: str, sequence: str) -> str:
    """Translate the supplied row to the one-based substitution notation of #121."""
    differences = [
        f"{a}{i}{b}"
        for i, (a, b) in enumerate(zip(reference, sequence, strict=True), start=1)
        if a != b
    ]
    # An unmodified row must not become an empty CSV field (pandas NaN).
    return ":".join(differences) or f"{reference[0]}1{reference[0]}"


def _read_results(path: Path, labels: list[str]) -> np.ndarray:
    with path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        if not {"mutant", "VenusREM2"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing VenusREM2 or mutant column")
        values = []
        for expected, row in zip(labels, reader, strict=True):
            if row["mutant"] != expected:
                raise ValueError("VenusREM2 returned rows in an unexpected order")
            value = float(row["VenusREM2"])
            if not math.isfinite(value):
                raise ValueError("Non-finite VenusREM2 score")
            values.append(value)
    return np.asarray(values)


def _run(work: Path) -> None:
    """Run the original CLI once per complete ProteinGym test set, offline."""
    checkpoints = [ROOT / "data" / f"ProSST-{k}" for k in CHECKPOINTS]
    script = ROOT / "upstream/venusrem2/compute_fitness.py"
    if not script.is_file() or not all(p.is_dir() for p in checkpoints):
        raise FileNotFoundError("VenusREM2 assets missing. Use the built image.")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--base_dir", str(work),
            "--output_scores_folder", str(work / "results"),
            "--model_name", *map(str, checkpoints),
        ],
        cwd=work,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_MODULES_CACHE": str(work / "modules"),
            "TRANSFORMERS_OFFLINE": "1",
        },
        check=True,
    )


class VenusREM2(BaseModel, Scorer):
    """ProteinGym zero-shot adapter for one complete substitution dataset."""

    name = "venusrem2"
    citations = ["arXiv:2609.34654"]
    requires_target = True
    requires_fixed_length = True
    handles_deletions = False
    handles_insertions = False
    requires_gpu = False
    supports_gpu = False
    supports_gpu_parallel = False
    supports_cpu_parallel = True
    required_entity_attributes = ["sequences", "structures"]
    optional_entity_attributes = None

    def __init__(self, device: str = "cpu"):
        if device != "cpu":
            raise ValueError("The benchmark image uses CPU PyTorch")
        self._system = None

    @property
    def system(self) -> System | None:
        return self._system

    @property
    def ready(self) -> bool:
        return self._system is not None

    @classmethod
    def can_model(cls, system: System, data=None) -> tuple[bool, str]:
        if data is not None:
            return False, "Zero-shot models do not take training data"
        if len(system) != 1 or system[0].type != "protein":
            return False, "Expected a single protein"
        target = system[0]
        if not target.defined_sequence() or not len(target.rep):
            return False, "Missing reference sequence"
        msa = target.sequences
        if msa is None or not msa.aligned or not msa.seqs:
            return False, "Missing aligned sequences"
        if not target.structures or len(target.structures) != 1:
            return False, "Expected exactly one structure"
        return True, ""

    def build(self, system: System, data=None, status_callback=None) -> Self:
        self.can_model_or_raise(system, data)
        target = system[0]
        reference = "".join(target.rep)
        rows = target.sequences.to_a3m().remove_inserts().seqs
        aligned = [row.seq.upper() for row in rows]
        if not aligned or aligned[0] != reference:
            raise ValueError("First alignment row must match the reference")
        if any(len(row) != len(reference) for row in aligned):
            raise ValueError("Inconsistent alignment lengths")
        chains = ensure_sequence(next(iter(target.structures.values())))
        if len(chains) != 1 or len(chains[0].chains()) != 1:
            raise ValueError("Expected one single-chain structure")
        self._reference = reference
        self._aligned = aligned
        self._structure = chains[0]
        self._system = system
        return self

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        self.ready_or_raise()
        if not instances:
            return []
        self._validate_instances(instances)
        status_start(status_callback, "Running the VenusREM2 benchmark adapter")
        labels = [_label(self._reference, "".join(row[0].rep)) for row in instances]
        with TemporaryDirectory(prefix="venusrem2-") as directory:
            work = Path(directory)
            for name in ("aa_seq", "msa", "pdb", "substitutions"):
                (work / name).mkdir()
            (work / "aa_seq/input.fasta").write_text(f">input\n{self._reference}\n")
            with (work / "msa/input.a2m").open("w") as fp:
                for i, row in enumerate(self._aligned):
                    fp.write(f">seq{i}/1-{len(row)}\n{row}\n")
            self._structure.to_file(str(work / "pdb/input.pdb"), format="pdb")
            with (work / "substitutions/input.csv").open("w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["mutant"])
                writer.writerows([label] for label in labels)
            _run(work)
            values = _read_results(work / "results/input.csv", labels)
        status_done(status_callback, "VenusREM2 complete")
        return assign_scores_to_instances(instances, values)
