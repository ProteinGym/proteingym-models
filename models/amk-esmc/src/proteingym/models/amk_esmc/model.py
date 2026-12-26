"""Supervised ESM-C sequence branch of CytoLex AMK for ProteinGym."""

from typing import Self, Sequence

import numpy as np
from evedesign.dataset import LabeledInstanceDataset
from evedesign.model import Scorer, SupervisedBaseModel, assign_scores_to_instances
from evedesign.system import System, SystemInstance
from evedesign.types import StatusCallback

from .features import Encoder
from .kernel import Readout


class AMKESMC(SupervisedBaseModel, Scorer):
    """Fit one sequence kernel using only the labels passed to build."""

    name = "amk-esmc"
    citations = [
        "https://github.com/CytoLex/AAKG-M",
        "https://biohub.ai/papers/esm_protein.pdf",
    ]
    requires_target = True
    requires_fixed_length = True
    handles_deletions = False
    handles_insertions = False
    requires_gpu = False
    supports_gpu = True
    supports_cpu_parallel = False
    supports_gpu_parallel = False
    required_entity_attributes = []
    optional_entity_attributes = ["sequences"]

    def __init__(
        self,
        model_dir_path: str,
        device: str = "cpu",
        batch_size: int = 8,
        seed: int = 42,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_dir_path = model_dir_path
        self.device = device
        self.batch_size = batch_size
        self.seed = seed
        self._system = None
        self.readout = None
        self.encoder = None

    @property
    def system(self):
        return self._system

    @property
    def ready(self):
        return self.readout is not None

    @classmethod
    def can_model(cls, system: System, data=None) -> tuple[bool, str]:
        if len(system) != 1 or system[0].type != "protein":
            return False, "AMK requires one protein"
        if not system[0].defined_sequence() or not len(system[0].rep):
            return False, "A nonempty reference sequence is required"
        if data is None or len(data.names) != 1:
            return False, "AMK requires one target column"
        return True, ""

    def build(
        self,
        system: System,
        data: LabeledInstanceDataset,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        self.can_model_or_raise(system, data)
        self.readout = None
        self._system = system
        instances, labels, _, _ = data.select(None, drop_missing=True)
        if not instances:
            raise ValueError("No labeled training instances")
        self._validate_instances(instances)
        sequences = ["".join(item[0].rep) for item in instances]
        if self.encoder is None:
            self.encoder = Encoder(self.model_dir_path, self.device, self.batch_size)
        msa = system[0].sequences
        rows = [] if msa is None else [s.seq for s in msa.seqs]
        self.encoder.set_reference("".join(system[0].rep), rows)
        x = self.encoder.encode(sequences)
        self.readout = Readout(x, labels, self.seed)
        # The runner scores training rows too. K alpha + mean = y - ridge * alpha.
        fitted = np.asarray(labels) - self.readout.ridge * self.readout.alpha
        self._fitted = dict(zip(sequences, fitted))
        return self

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        self.ready_or_raise()
        self._validate_instances(instances)
        sequences = ["".join(item[0].rep) for item in instances]
        unseen = list(dict.fromkeys(s for s in sequences if s not in self._fitted))
        scores = self._fitted.copy()
        for start in range(0, len(unseen), 256):
            batch = unseen[start : start + 256]
            values = self.readout.predict(self.encoder.encode(batch))
            scores.update(zip(batch, values))
        return assign_scores_to_instances(
            instances, [float(scores[s]) for s in sequences]
        )
