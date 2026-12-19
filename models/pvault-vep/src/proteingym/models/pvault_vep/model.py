"""
evedesign wrapper around pvault-VEP via `pvault score-dms`.

Runs fully offline on CPU using the static `pvault` binary and zero-copy
`mmap`-backed `.pvvep` weights. Supports substitutions, multi-mutants, and
indels on a single calibrated scale across `3D+MSA`, `3D-only`, and `MSA-only`
datasets.
"""

from __future__ import annotations

import csv
import math
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from evedesign.constants import VALID_AA_SORTED
from evedesign.model import BaseModel, Scorer, assign_scores_to_instances
from evedesign.sequence import Sequences
from evedesign.structure import Structure
from evedesign.system import Protein, System, SystemInstance
from evedesign.types import RepSequence, StatusCallback
from evedesign.utils import status_done, status_start

type Modality = Literal["auto", "3d_only", "msa_only"]
type PdbSource = Literal["auto", "predicted", "experimental"]
type StructureMap = Mapping[str, Structure | Sequence[Structure] | None]

_VALID_AA_SET = frozenset(VALID_AA_SORTED)
_VALID_MODALITIES: tuple[Modality, ...] = ("auto", "3d_only", "msa_only")
_VALID_PDB_SOURCES: tuple[PdbSource, ...] = ("auto", "predicted", "experimental")
_MAX_SINGLE_WINDOW_LEN = 2048


class ExternalToolError(RuntimeError):
    """Raised when the `pvault` binary exits non-zero or returns malformed output."""


def _normalize_sequence(rep: str | RepSequence | Sequence[str]) -> str:
    """Convert an evedesign EntityInstance `rep` into an ungapped uppercase sequence."""
    raw = rep if isinstance(rep, str) else "".join(str(ch) for ch in rep)
    return raw.replace("-", "").replace(".", "").strip().upper()


def _has_usable_structures(structures: StructureMap | None) -> bool:
    """Return True when `entity.structures` contains at least one Structure object."""
    if not structures:
        return False
    for val in structures.values():
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            if any(item is not None for item in val):
                return True
        elif val is not None:
            return True
    return False


def _format_msa_for_pvault(
    target_rep: str, sequences: Sequences
) -> tuple[str, int, int]:
    """Serialize an aligned evedesign `Sequences` object for `pvault score-dms`,
    preserving lowercase insertion columns for MSA indel statistics.

    Supports `.a3m`, fixed-width `.a2m`, and aligned `.fasta` inputs without
    requiring `sequences.to_a3m()` (which raises `NotImplementedError` for
    non-a3m formats in `evedesign==0.0.8`), and supports both full-length MSAs
    and uniquely localized cropped domain MSAs via `(msa_start_1based,
    msa_end_1based)`.
    """
    raw_seqs = [str(seq_obj.seq).strip() for seq_obj in sequences.seqs]
    raw_seqs = [s for s in raw_seqs if s]
    if len(raw_seqs) < 2:
        raise ValueError(
            "MSA must contain at least 2 sequences (query plus >= 1 homolog)."
        )

    first_raw = raw_seqs[0]
    first_len = len(first_raw)
    target_len = len(target_rep)

    # Case 1: Fixed-width aligned A2M/FASTA (full-length or cropped domain), where
    # all rows share identical width and row 0 matches a unique contiguous span of
    # target_rep case-insensitively (e.g. EVcouplings lowercase focus-off columns).
    if (
        0 < first_len <= target_len
        and "-" not in first_raw
        and "." not in first_raw
        and all(len(s) == first_len for s in raw_seqs)
    ):
        first_upper = first_raw.upper()
        pos0 = target_rep.find(first_upper)
        if pos0 >= 0:
            if target_rep.find(first_upper, pos0 + 1) != -1:
                raise ValueError(
                    f"Cropped MSA query ({first_len} aa) occurs multiple "
                    "times in target sequence; cannot infer unique "
                    "MSA_start/MSA_end."
                )
            lines: list[str] = []
            for idx, seq_str in enumerate(raw_seqs):
                header = "query" if idx == 0 else f"seq_{idx}"
                lines.append(f">{header}")
                lines.append(seq_str)
            return "\n".join(lines) + "\n", pos0 + 1, pos0 + first_len

    # Case 2: Variable-width A3M (or aligned FASTA with match-column width <= target).
    first_match = "".join(ch for ch in first_raw if ch.isupper() or ch == "-")
    msa_start_1based = 1
    msa_end_1based = target_len
    expected_query = target_rep

    if len(first_match) != target_len:
        if "-" in first_match:
            raise ValueError(
                "Cropped MSA query row contains gap characters '-' and cannot "
                "be mapped to a contiguous (MSA_start, MSA_end) span."
            )
        pos0 = target_rep.find(first_match) if first_match else -1
        if pos0 < 0:
            raise ValueError(
                f"MSA match-column width ({len(first_match)}) does not match "
                f"target sequence length ({target_len}) and is not a contiguous "
                "substring of the target sequence."
            )
        if target_rep.find(first_match, pos0 + 1) != -1:
            raise ValueError(
                f"Cropped MSA query ({len(first_match)} aa) occurs multiple "
                "times in target sequence; cannot infer unique MSA_start/MSA_end."
            )
        msa_start_1based = pos0 + 1
        msa_end_1based = pos0 + len(first_match)
        expected_query = first_match

    # Always emit pure uppercase `expected_query` as row 0 (`>query`) so lowercase
    # query insertions in A3M row 0 never trigger fixed-width A2M decoding in pvault.
    lines = [">query", expected_query]
    start_idx = 1 if first_match == expected_query else 0
    for idx in range(start_idx, len(raw_seqs)):
        lines.append(f">seq_{idx}")
        lines.append(raw_seqs[idx])

    return "\n".join(lines) + "\n", msa_start_1based, msa_end_1based


def _export_structures_to_pdb_texts(
    structures: StructureMap,
    structure_name: str | None,
    target_len: int,
) -> list[tuple[str, str]]:
    """Serialize selected evedesign `Structure` object(s) into in-memory PDB strings
    so the built model remains self-contained and picklable without live temp dirs.

    For normal-length proteins (`target_len <= 2048`), `pvault score-dms` reads a
    single PDB file (pipe-separated multi-fragment specs are only parsed for giant
    proteins `L > 2048`), so multiple structures require `structure_name`.
    """
    non_empty: dict[str, list[Structure]] = {}
    for key, item in structures.items():
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            items = [s for s in item if s is not None]
        elif item is not None:
            items = [item]
        else:
            items = []
        if items:
            non_empty[key] = items

    if not non_empty:
        return []

    if structure_name is not None:
        if structure_name not in non_empty:
            raise ValueError(
                f"structure_name={structure_name!r} not found in entity structures; "
                f"available keys: {list(non_empty.keys())}"
            )
        selected = non_empty[structure_name]
    elif target_len <= _MAX_SINGLE_WINDOW_LEN:
        if len(non_empty) > 1:
            raise ValueError(
                "Entity has more than one structure for L <= 2048; set "
                f"structure_name to select one of: {list(non_empty.keys())}"
            )
        selected = next(iter(non_empty.values()))
    else:
        selected = [s for items in non_empty.values() for s in items]

    if target_len <= _MAX_SINGLE_WINDOW_LEN and len(selected) > 1:
        raise ValueError(
            f"Selected structure contains {len(selected)} structures for "
            "L <= 2048; pass a single-chain monomer structure."
        )

    for idx, struct_obj in enumerate(selected):
        chains = struct_obj.chains()
        if len(chains) != 1:
            raise ValueError(
                f"Structure {idx} has {len(chains)} chains ({chains}); "
                "pvault-VEP only models single-chain monomer structures."
            )

    pdb_texts: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, struct_obj in enumerate(selected):
            fname = f"structure_{idx}.pdb"
            out_path = tmp_dir / fname
            struct_obj.to_file(str(out_path), format="pdb")
            pdb_texts.append((fname, out_path.read_text(encoding="utf-8")))
    return pdb_texts


def _pdb_texts_have_nonzero_bfactor(pdb_texts: Sequence[tuple[str, str]]) -> bool:
    """Return True if any ATOM record carries a non-zero finite B-factor/pLDDT value.

    `proteingym-base`'s `AtomArray` loader currently omits `b_factor` annotations,
    causing `biotite` to write `0.00` into columns 61..66 of exported PDBs. Passing
    such headerless all-zero PDBs to `pvault --pdb-source auto` would misclassify
    every residue as `pLDDT = 0.0` (zeroing out the 3D structure tower). Detecting
    absent B-factors lets us route cleanly to `--pdb-source experimental`
    (`plddt = None`) without fabricating synthetic confidence scores.
    """
    for _fname, text in pdb_texts:
        for line in text.splitlines():
            if not line.startswith("ATOM  ") or len(line) < 66:
                continue
            try:
                val = float(line[60:66].strip())
            except ValueError:
                continue
            if math.isfinite(val) and abs(val) > 1e-6:
                return True
    return False


def _build_substitution_spec(wt_seq: str, mut_seq: str) -> str | None:
    """Return a colon-separated 1-based ProteinGym mutant spec (`A12V:K89E`) when
    `mut_seq` is a pure equal-length standard-AA substitution of `wt_seq`, `""` when
    identical to WT, or `None` when indels / non-standard characters are present.
    """
    if len(mut_seq) != len(wt_seq):
        return None
    if mut_seq == wt_seq:
        return ""
    edits: list[str] = []
    for pos0, (wt_aa, mut_aa) in enumerate(zip(wt_seq, mut_seq)):
        if wt_aa == mut_aa:
            continue
        if wt_aa not in _VALID_AA_SET or mut_aa not in _VALID_AA_SET:
            return None
        edits.append(f"{wt_aa}{pos0 + 1}{mut_aa}")
    return ":".join(edits)


class PvaultVepModel(BaseModel, Scorer):
    """Zero-shot variant effect predictor powered by `pvault-VEP`."""

    name: str = "pvault-vep"
    citations: ClassVar[list[str]] = [
        "10.5281/zenodo.25201269",
        "10.5281/zenodo.25425692",
    ]

    requires_target: bool = True
    requires_fixed_length: bool = False
    handles_deletions: bool = True
    handles_insertions: bool = True
    requires_gpu: bool = False
    supports_gpu: bool = False
    supports_gpu_parallel: bool = False
    supports_cpu_parallel: bool = True

    required_entity_attributes: ClassVar[list[str] | None] = None
    optional_entity_attributes: ClassVar[list[str] | None] = [
        "sequences",
        "structures",
    ]

    def __init__(
        self,
        vep_model_path: str | PathLike[str] = (
            "/opt/program/weights/pvvep08_v82_poe_c2_fold1.pvvep"
        ),
        pvault_binary: str | PathLike[str] = "pvault",
        modality: Modality = "auto",
        pdb_source: PdbSource = "auto",
        threads: int | None = None,
        structure_name: str | None = None,
    ) -> None:
        if modality not in _VALID_MODALITIES:
            raise ValueError(
                f"Invalid modality={modality!r}; expected one of {_VALID_MODALITIES}"
            )
        if pdb_source not in _VALID_PDB_SOURCES:
            raise ValueError(
                f"Invalid pdb_source={pdb_source!r}; "
                f"expected one of {_VALID_PDB_SOURCES}"
            )
        if threads is not None and threads < 1:
            raise ValueError(f"threads must be >= 1 or None, got {threads}")

        self.vep_model_path: str = str(vep_model_path)
        self.pvault_binary: str = str(pvault_binary)
        self.modality: Modality = modality
        self.pdb_source: PdbSource = pdb_source
        self.threads: int | None = int(threads) if threads is not None else None
        self.structure_name: str | None = structure_name

        self._system: System | None = None
        self._target_rep: str | None = None
        self._msa_a3m: str | None = None
        self._msa_start_1based: int | None = None
        self._msa_end_1based: int | None = None
        self._pdb_texts: list[tuple[str, str]] = []
        self._effective_pdb_source: PdbSource = pdb_source

    @property
    def system(self) -> System | None:
        return self._system

    @property
    def ready(self) -> bool:
        return (
            self._system is not None
            and self._target_rep is not None
            and (self._msa_a3m is not None or bool(self._pdb_texts))
        )

    @classmethod
    def can_model(cls, system: System, data: Any = None) -> tuple[bool, str]:
        if data is not None:
            return (
                False,
                "Zero-shot pvault-VEP does not accept supervised training data",
            )

        if len(system) != 1:
            return False, "Can only model a single-component protein system"

        target = system[0]
        if not isinstance(target, Protein):
            return False, "Can only model a single-component protein system"
        if not target.defined_sequence() or target.rep is None:
            return False, "Entity must define a wild-type target sequence (`rep`)"

        raw_wt = "".join(str(ch) for ch in target.rep).strip().upper()
        if not raw_wt or "-" in raw_wt or "*" in raw_wt:
            return (
                False,
                (
                    "Wild-type target sequence (`rep`) must not be empty or contain "
                    "gaps ('-') or masks ('*')"
                ),
            )

        has_msa = (
            target.sequences is not None
            and len(target.sequences.seqs) >= 2
            and bool(target.sequences.aligned)
        )
        has_struct = _has_usable_structures(target.structures)

        if not has_msa and not has_struct:
            return (
                False,
                (
                    "pvault-VEP requires at least one aligned MSA with >= 2 sequences "
                    "(`entity.sequences`) or a 3D structure (`entity.structures`)"
                ),
            )

        return True, ""

    def build(
        self,
        system: System,
        data: None = None,
        status_callback: StatusCallback | None = None,
    ) -> Self:
        self.can_model_or_raise(system, data)
        status_start(status_callback, "Preparing pvault-VEP target inputs")

        target = system[0]
        if not isinstance(target, Protein) or target.rep is None:
            raise ValueError(
                "System must contain a single Protein with a defined target sequence."
            )
        target_rep = _normalize_sequence(target.rep)
        if not target_rep:
            raise ValueError("Wild-type target sequence is empty after normalization.")

        sequences = target.sequences
        has_msa = (
            sequences is not None
            and len(sequences.seqs) >= 2
            and bool(sequences.aligned)
        )
        structures = target.structures
        has_struct = _has_usable_structures(structures)

        if self.modality == "3d_only" and not has_struct:
            raise ValueError(
                "modality='3d_only' requires at least one 3D structure "
                "in entity.structures"
            )
        if self.modality == "msa_only" and not has_msa:
            raise ValueError(
                "modality='msa_only' requires an aligned MSA (>= 2 sequences) "
                "in entity.sequences"
            )

        msa_a3m: str | None = None
        msa_start_1based: int | None = None
        msa_end_1based: int | None = None
        if has_msa and sequences is not None and self.modality != "3d_only":
            msa_a3m, msa_start_1based, msa_end_1based = _format_msa_for_pvault(
                target_rep, sequences
            )

        pdb_texts: list[tuple[str, str]] = []
        if has_struct and structures is not None and self.modality != "msa_only":
            pdb_texts = _export_structures_to_pdb_texts(
                structures,
                self.structure_name,
                target_len=len(target_rep),
            )

        if msa_a3m is None and not pdb_texts:
            raise ValueError(
                "No usable MSA or 3D structure remained after applying modality filter."
            )

        effective_pdb_source: PdbSource = self.pdb_source
        if (
            self.pdb_source == "auto"
            and pdb_texts
            and not _pdb_texts_have_nonzero_bfactor(pdb_texts)
        ):
            effective_pdb_source = "experimental"

        self._system = system
        self._target_rep = target_rep
        self._msa_a3m = msa_a3m
        self._msa_start_1based = msa_start_1based
        self._msa_end_1based = msa_end_1based
        self._pdb_texts = pdb_texts
        self._effective_pdb_source = effective_pdb_source

        status_done(status_callback, "pvault-VEP inputs ready")
        return self

    def _run_pvault_score_dms(
        self,
        work_dir: Path,
        track: Literal["dms-subs", "dms-indels"],
        rows: Sequence[str],
    ) -> list[float]:
        """Run `pvault score-dms --mode standalone` on a single synthetic assay."""
        assert self._target_rep is not None

        assays_dir = work_dir / "assays"
        out_dir = work_dir / "out"
        assays_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        assay_filename = "target_assay.csv"
        assay_csv = assays_dir / assay_filename
        col_name = "mutant" if track == "dms-subs" else "mutated_sequence"
        with assay_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([col_name])
            for row_val in rows:
                writer.writerow([row_val])

        msa_filename = ""
        msa_dir: Path | None = None
        if self._msa_a3m is not None:
            msa_dir = work_dir / "msa"
            msa_dir.mkdir(parents=True, exist_ok=True)
            msa_filename = "target.a3m"
            (msa_dir / msa_filename).write_text(self._msa_a3m, encoding="utf-8")

        pdb_spec = ""
        pdb_dir: Path | None = None
        if self._pdb_texts:
            pdb_dir = work_dir / "pdb"
            pdb_dir.mkdir(parents=True, exist_ok=True)
            names: list[str] = []
            for fname, text in self._pdb_texts:
                (pdb_dir / fname).write_text(text, encoding="utf-8")
                names.append(fname)
            pdb_spec = "|".join(names)

        ref_csv = work_dir / "reference.csv"
        msa_start_str = (
            str(self._msa_start_1based) if self._msa_start_1based is not None else ""
        )
        msa_end_str = (
            str(self._msa_end_1based) if self._msa_end_1based is not None else ""
        )
        with ref_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "DMS_id",
                    "DMS_filename",
                    "target_seq",
                    "MSA_filename",
                    "MSA_start",
                    "MSA_end",
                    "pdb_file",
                ]
            )
            writer.writerow(
                [
                    "target_assay",
                    assay_filename,
                    self._target_rep,
                    msa_filename,
                    msa_start_str,
                    msa_end_str,
                    pdb_spec,
                ]
            )

        cmd: list[str] = [
            self.pvault_binary,
            "score-dms",
            "--mode",
            "standalone",
            "--track",
            track,
            "--vep-model",
            self.vep_model_path,
            "--reference",
            str(ref_csv),
            "--assays-dir",
            str(assays_dir),
            "--out-dir",
            str(out_dir),
            "--score-column",
            "pvault_score",
            "--pdb-source",
            self._effective_pdb_source,
        ]
        if self.threads is not None:
            cmd.extend(["--threads", str(self.threads)])
        if msa_dir is not None:
            cmd.extend(["--msa-dir", str(msa_dir)])
        if pdb_dir is not None:
            cmd.extend(["--pdb-dir", str(pdb_dir)])
        if self.modality == "3d_only":
            cmd.append("--3d-only")
        elif self.modality == "msa_only":
            cmd.append("--msa-only")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
        except OSError as exc:
            raise ExternalToolError(
                f"Failed to execute pvault binary {self.pvault_binary!r}: {exc}"
            ) from exc

        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-4000:]
            raise ExternalToolError(
                f"pvault score-dms exited with status {proc.returncode}\n"
                f"--- command ---\n{' '.join(cmd)}\n"
                f"--- output tail ---\n{tail}"
            )

        out_csv = out_dir / assay_filename
        if not out_csv.is_file():
            raise ExternalToolError(
                f"pvault score-dms succeeded but did not emit '{out_csv}'"
            )

        scores: list[float] = []
        with out_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_score = row.get("pvault_score")
                if raw_score is None:
                    raise ExternalToolError(
                        f"Missing 'pvault_score' column in '{out_csv}'"
                    )
                try:
                    score_val = float(raw_score)
                except ValueError as exc:
                    raise ExternalToolError(
                        f"Malformed score ({raw_score!r}) returned by pvault score-dms"
                    ) from exc
                if not math.isfinite(score_val):
                    raise ExternalToolError(
                        f"Non-finite score ({raw_score!r}) returned by pvault score-dms"
                    )
                scores.append(score_val)

        if len(scores) != len(rows):
            raise ExternalToolError(
                f"Score count mismatch: submitted {len(rows)} rows, "
                f"received {len(scores)} scores from '{out_csv}'"
            )
        return scores

    def score(
        self,
        instances: Sequence[SystemInstance],
        status_callback: StatusCallback | None = None,
    ) -> list[SystemInstance]:
        self.ready_or_raise()
        assert self._target_rep is not None

        if len(instances) == 0:
            empty_scored: list[SystemInstance] = assign_scores_to_instances(
                instances, []
            )
            return empty_scored

        self._validate_instances(instances)
        status_start(
            status_callback, f"Scoring {len(instances)} variants with pvault-VEP"
        )

        cleaned_seqs: list[str] = []
        for idx, inst in enumerate(instances):
            rep = inst[0].rep
            if rep is None:
                raise ValueError(f"Instance {idx} has no sequence representation.")
            seq = _normalize_sequence(rep)
            if not seq:
                raise ValueError(f"Instance {idx} has an empty sequence.")
            cleaned_seqs.append(seq)

        # Check whether every instance is a pure equal-length substitution (or exact WT)
        sub_specs = [
            _build_substitution_spec(self._target_rep, seq) for seq in cleaned_seqs
        ]
        all_pure_subs = all(spec is not None for spec in sub_specs)

        final_scores: list[float]
        if all_pure_subs:
            non_wt_pairs = [(i, spec) for i, spec in enumerate(sub_specs) if spec]
            if not non_wt_pairs:
                final_scores = [0.0] * len(instances)
            else:
                non_wt_indices = [i for i, _ in non_wt_pairs]
                non_wt_specs = [spec for _, spec in non_wt_pairs]
                with tempfile.TemporaryDirectory() as tmp:
                    sub_scores = self._run_pvault_score_dms(
                        Path(tmp), "dms-subs", non_wt_specs
                    )
                final_scores = [0.0] * len(instances)
                for idx, sc in zip(non_wt_indices, sub_scores, strict=True):
                    final_scores[idx] = sc
        else:
            # Unified `dms-indels` path handles WT (0.0), equal-length substitutions,
            # and deletions/insertions on one consistent physical scale.
            with tempfile.TemporaryDirectory() as tmp:
                final_scores = self._run_pvault_score_dms(
                    Path(tmp), "dms-indels", cleaned_seqs
                )

        status_done(status_callback, "pvault-VEP scoring complete")
        scored: list[SystemInstance] = assign_scores_to_instances(
            instances, final_scores
        )
        return scored
