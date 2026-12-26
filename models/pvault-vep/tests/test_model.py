"""Unit and integration tests for the evedesign-wrapped pvault-VEP model."""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import biotite.structure as struc
import dill
import numpy as np
import pytest
from evedesign.sequence import Sequence, Sequences
from evedesign.structure import Structure
from evedesign.system import EntityInstance, Protein, System, SystemInstance

from proteingym.models.pvault_vep.model import (
    PvaultVepModel,
    _build_substitution_spec,
    _format_msa_for_pvault,
    _normalize_sequence,
)

_WT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"

_AA3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def _make_synthetic_backbone(
    seq: str, *, include_bfactor: bool = True, chain_id: str = "A"
) -> Structure:
    """Create a minimal synthetic single-chain alpha-helical backbone AtomArray."""
    atoms: list[struc.Atom] = []
    for idx, aa in enumerate(seq):
        res_id = idx + 1
        res_name = _AA3[aa]
        theta = idx * (100.0 * np.pi / 180.0)
        z = idx * 1.5
        r = 2.3
        ca = np.array([r * np.cos(theta), r * np.sin(theta), z], dtype=np.float32)
        n_pos = ca + np.array([-0.8, -0.6, -0.7], dtype=np.float32)
        c_pos = ca + np.array([0.8, 0.5, 0.7], dtype=np.float32)
        o_pos = c_pos + np.array([0.0, 1.2, 0.2], dtype=np.float32)
        for atom_name, elem, coord in (
            ("N", "N", n_pos),
            ("CA", "C", ca),
            ("C", "C", c_pos),
            ("O", "O", o_pos),
        ):
            kwargs: dict[str, object] = {
                "coord": coord,
                "chain_id": chain_id,
                "res_id": res_id,
                "res_name": res_name,
                "atom_name": atom_name,
                "element": elem,
            }
            if include_bfactor:
                kwargs["b_factor"] = 90.0
            atoms.append(struc.Atom(**kwargs))
    return Structure(struc.array(atoms))


def _make_synthetic_msa(
    wt: str,
    *,
    fmt: Literal["a3m", "a2m", "fasta", "fasta_unaligned"] = "a3m",
) -> Sequences:
    """Create a small aligned MSA (with lowercase insertions when fmt == 'a3m')."""
    if fmt == "a3m":
        rows = [
            wt,
            wt[:5] + "V" + wt[6:],
            wt[:10] + "aa" + "E" + wt[11:],
            "L" + wt[1:15] + "A" + wt[16:],
            wt[:20] + "-" + wt[21:],
            wt[:3] + "S" + wt[4:25] + "K" + wt[26:],
        ]
    else:
        rows = [
            wt,
            wt[:5] + "V" + wt[6:],
            "L" + wt[1:15] + "A" + wt[16:],
            wt[:20] + "-" + wt[21:],
        ]
    return Sequences(
        seqs=[Sequence(seq=r, id=f"s{i}") for i, r in enumerate(rows)],
        aligned=True,
        type="protein",
        format=fmt,
    )


def _make_system(
    with_msa: bool = True,
    with_struct: bool = True,
    *,
    include_bfactor: bool = True,
) -> System:
    structs: dict[str, Structure | list[Structure]] = (
        {"af2": _make_synthetic_backbone(_WT, include_bfactor=include_bfactor)}
        if with_struct
        else {}
    )
    return System(
        [
            Protein(
                first_index=1,
                rep=_WT,
                sequences=_make_synthetic_msa(_WT) if with_msa else None,
                structures=structs,
            )
        ]
    )


def _find_local_pvault_and_weights() -> tuple[str, str] | None:
    bin_candidates = [
        os.environ.get("PVAULT_BINARY", ""),
        shutil.which("pvault") or "",
        "/usr/local/bin/pvault",
    ]
    weight_candidates = [
        os.environ.get("PVAULT_VEP_MODEL", ""),
        "/opt/program/weights/pvvep08_v82_poe_c2_fold1.pvvep",
    ]
    found_bin = next((p for p in bin_candidates if p and Path(p).is_file()), None)
    found_w = next((p for p in weight_candidates if p and Path(p).is_file()), None)
    if found_bin and found_w:
        return found_bin, found_w
    return None


def _require_score(inst: SystemInstance) -> float:
    assert inst.score is not None
    assert math.isfinite(inst.score)
    return inst.score


def test_helper_normalization_and_sub_specs() -> None:
    assert _normalize_sequence("mk-ta.y") == "MKTAY"
    assert _build_substitution_spec("MKTAY", "MKTAY") == ""
    assert _build_substitution_spec("MKTAY", "MKVAF") == "T3V:Y5F"
    assert _build_substitution_spec("MKTAY", "MKAY") is None
    assert _build_substitution_spec("MKTAY", "MKXAY") is None


def test_msa_formatting_a3m_a2m_fasta_and_cropped_domains() -> None:
    # 1. Standard A3M preserves homolog lowercase insertions
    a3m, msa_start, msa_end = _format_msa_for_pvault(_WT, _make_synthetic_msa(_WT))
    assert (msa_start, msa_end) == (1, len(_WT))
    assert "aa" in a3m
    lines = [ln for ln in a3m.splitlines() if not ln.startswith(">")]
    assert lines[0] == _WT

    # 2. A3M row 0 with lowercase query insertions must emit pure uppercase row 0
    #    so pvault stays in variable-width A3M mode rather than fixed-width A2M mode
    a3m_lower_q = Sequences(
        seqs=[
            Sequence(seq=_WT[:5] + "gg" + _WT[5:], id="q"),
            Sequence(seq=_WT[:10] + "aa" + "E" + _WT[11:], id="h1"),
        ],
        aligned=True,
        type="protein",
        format="a3m",
    )
    out_a3m, s1, e1 = _format_msa_for_pvault(_WT, a3m_lower_q)
    assert (s1, e1) == (1, len(_WT))
    out_rows = [ln for ln in out_a3m.splitlines() if not ln.startswith(">")]
    assert out_rows[0] == _WT
    assert "aa" in out_rows[1]

    # 3. Fixed-width A2M with lowercase focus-off prefix stays full-length 1..L
    fixed_a2m = Sequences(
        seqs=[
            Sequence(seq=_WT[:3].lower() + _WT[3:], id="q"),
            Sequence(seq=_WT[:3].lower() + "V" + _WT[4:], id="h1"),
        ],
        aligned=True,
        type="protein",
        format="a2m",
    )
    out_fixed, sf, ef = _format_msa_for_pvault(_WT, fixed_a2m)
    assert (sf, ef) == (1, len(_WT))
    assert out_fixed.splitlines()[1] == _WT[:3].lower() + _WT[3:]

    # 4. Aligned FASTA format (previously crashed Sequences.to_a3m()) works cleanly
    out_fa, sfa, efa = _format_msa_for_pvault(
        _WT, _make_synthetic_msa(_WT, fmt="fasta")
    )
    assert (sfa, efa) == (1, len(_WT))
    assert out_fa.splitlines()[1] == _WT

    # 5. Cropped domain MSA covering residues 6..25 (1-based) of _WT
    crop = _WT[5:25]
    crop_a3m, c_start, c_end = _format_msa_for_pvault(
        _WT, _make_synthetic_msa(crop)
    )
    assert (c_start, c_end) == (6, 25)
    assert crop_a3m.splitlines()[1] == crop

    # 6. Cropped fixed-width A2M with leading & internal lowercase focus-off columns
    #    (note evedesign tags loaded MSAs with format='a3m')
    lead_a2m_q = crop[:3].lower() + crop[3:]
    lead_a2m_h = "---" + crop[3:10] + "V" + crop[11:]
    lead_out, ls, le = _format_msa_for_pvault(
        _WT,
        Sequences(
            seqs=[Sequence(seq=lead_a2m_q, id="q"), Sequence(seq=lead_a2m_h, id="h1")],
            aligned=True,
            type="protein",
            format="a3m",
        ),
    )
    assert (ls, le) == (6, 25)
    assert lead_out.splitlines()[1] == lead_a2m_q
    assert lead_out.splitlines()[3] == lead_a2m_h

    mid_a2m_q = crop[:3] + crop[3:6].lower() + crop[6:]
    mid_a2m_h = crop[:3] + "---" + crop[6:12] + "V" + crop[13:]
    mid_out, ms, me = _format_msa_for_pvault(
        _WT,
        Sequences(
            seqs=[Sequence(seq=mid_a2m_q, id="q"), Sequence(seq=mid_a2m_h, id="h1")],
            aligned=True,
            type="protein",
            format="a3m",
        ),
    )
    assert (ms, me) == (6, 25)
    assert mid_out.splitlines()[1] == mid_a2m_q
    assert mid_out.splitlines()[3] == mid_a2m_h

    # 7. Ambiguous repeated crop substring raises cleanly (both A3M and fixed-width A2M)
    repeat_wt = "ACDEFGHIKL" * 3
    repeat_msa = Sequences(
        seqs=[Sequence(seq="ACDEFGHIKL", id="q"), Sequence(seq="ACDEFGHIKA", id="h")],
        aligned=True,
        type="protein",
        format="a3m",
    )
    with pytest.raises(ValueError, match="multiple times"):
        _format_msa_for_pvault(repeat_wt, repeat_msa)

    repeat_a2m = Sequences(
        seqs=[Sequence(seq="acdEFGHIKL", id="q"), Sequence(seq="---EFGHIKA", id="h")],
        aligned=True,
        type="protein",
        format="a3m",
    )
    with pytest.raises(ValueError, match="multiple times"):
        _format_msa_for_pvault(repeat_wt, repeat_a2m)


def test_can_model_modalities_and_rejections() -> None:
    ok, msg = PvaultVepModel.can_model(_make_system(with_msa=True, with_struct=True))
    assert ok, msg
    ok, msg = PvaultVepModel.can_model(_make_system(with_msa=True, with_struct=False))
    assert ok, msg
    ok, msg = PvaultVepModel.can_model(_make_system(with_msa=False, with_struct=True))
    assert ok, msg

    # Reject neither MSA nor structure, or empty structure list, or 1-row MSA
    ok, _ = PvaultVepModel.can_model(_make_system(with_msa=False, with_struct=False))
    assert not ok

    empty_struct_sys = System(
        [Protein(first_index=1, rep=_WT, sequences=None, structures={"af2": []})]
    )
    ok, _ = PvaultVepModel.can_model(empty_struct_sys)
    assert not ok

    one_row_msa = Sequences(
        seqs=[Sequence(seq=_WT, id="q")], aligned=True, type="protein", format="a3m"
    )
    one_row_sys = System(
        [Protein(first_index=1, rep=_WT, sequences=one_row_msa, structures={})]
    )
    ok, _ = PvaultVepModel.can_model(one_row_sys)
    assert not ok

    # Reject masked/gapped WT rep and supervised data
    gapped_wt_sys = System(
        [
            Protein(
                first_index=1,
                rep="MKT*YIAKQR",
                sequences=None,
                structures={"af2": _make_synthetic_backbone("MKTAYIAKQR")},
            )
        ]
    )
    ok, _ = PvaultVepModel.can_model(gapped_wt_sys)
    assert not ok

    ok, _ = PvaultVepModel.can_model(_make_system(), data="unexpected")
    assert not ok


def test_multi_structure_and_multichain_validation() -> None:
    # Multiple structures for L <= 2048 require explicit structure_name
    s1 = _make_synthetic_backbone(_WT)
    s2 = _make_synthetic_backbone(_WT)
    multi_sys = System(
        [
            Protein(
                first_index=1,
                rep=_WT,
                sequences=_make_synthetic_msa(_WT),
                structures={"af2": s1, "xtal": s2},
            )
        ]
    )
    with pytest.raises(ValueError, match="structure_name"):
        PvaultVepModel().build(multi_sys)

    # Selecting by structure_name succeeds
    m_sel = PvaultVepModel(structure_name="xtal").build(multi_sys)
    assert len(m_sel._pdb_texts) == 1

    # Multi-chain structure is rejected cleanly
    a1 = _make_synthetic_backbone(_WT[:10], chain_id="A").atom_array
    a2 = _make_synthetic_backbone(_WT[:10], chain_id="B").atom_array
    two_chain = Structure(a1 + a2)
    two_chain_sys = System(
        [
            Protein(
                first_index=1,
                rep=_WT[:10],
                sequences=None,
                structures={"dimer": two_chain},
            )
        ]
    )
    with pytest.raises(ValueError, match="single-chain"):
        PvaultVepModel().build(two_chain_sys)


def test_invalid_init_params_rejected() -> None:
    with pytest.raises(ValueError, match="modality"):
        PvaultVepModel(modality="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pdb_source"):
        PvaultVepModel(pdb_source="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threads"):
        PvaultVepModel(threads=0)


def test_build_and_dill_roundtrip_without_binary() -> None:
    model = PvaultVepModel(vep_model_path="/nonexistent", pvault_binary="/nonexistent")
    model.build(_make_system(with_msa=True, with_struct=True, include_bfactor=True))
    assert model.ready
    assert model._effective_pdb_source == "auto"
    restored = dill.loads(dill.dumps(model))
    assert restored.ready
    assert restored._target_rep == _WT
    assert restored._msa_a3m is not None
    assert len(restored._pdb_texts) == 1
    assert restored._effective_pdb_source == "auto"

    # Absent b_factor (proteingym-base .pgdata behavior) routes to experimental
    model_no_bf = PvaultVepModel(
        vep_model_path="/nonexistent", pvault_binary="/nonexistent"
    )
    model_no_bf.build(
        _make_system(with_msa=True, with_struct=True, include_bfactor=False)
    )
    assert model_no_bf._effective_pdb_source == "experimental"


def test_score_validation_and_monkeypatched_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = PvaultVepModel(
        vep_model_path="/fake/model.pvvep",
        pvault_binary="/fake/pvault",
        modality="3d_only",
        threads=2,
    ).build(_make_system(with_msa=True, with_struct=True, include_bfactor=False))

    # Empty instances short-circuit
    assert model.score([]) == []

    # Invalid instance (rep=None) rejected by _validate_instances
    with pytest.raises(ValueError):
        model.score([SystemInstance([EntityInstance(rep=None)])])

    captured_cmd: list[str] = []

    def fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        assays_dir = Path(cmd[cmd.index("--assays-dir") + 1])
        with (assays_dir / "target_assay.csv").open() as fh:
            n_rows = sum(1 for _ in fh) - 1
        with (out_dir / "target_assay.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["mutant", "pvault_score"])
            for i in range(n_rows):
                w.writerow([f"m{i}", f"{-0.5 * (i + 1):.4f}"])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    sub = _WT[:4] + "V" + _WT[5:]
    res = model.score(
        [
            SystemInstance([EntityInstance(rep=_WT)]),
            SystemInstance([EntityInstance(rep=sub)]),
        ]
    )
    assert res[0].score == pytest.approx(0.0)
    assert res[1].score == pytest.approx(-0.5)
    assert "--3d-only" in captured_cmd
    assert "--msa-dir" not in captured_cmd
    assert captured_cmd[captured_cmd.index("--pdb-source") + 1] == "experimental"
    assert captured_cmd[captured_cmd.index("--threads") + 1] == "2"

    # Default threads=None omits --threads so pvault auto-scales to cgroup/affinity
    captured_default_cmd: list[str] = []

    def fake_run_default(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        captured_default_cmd.extend(cmd)
        return fake_run(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run_default)
    default_model = PvaultVepModel(
        vep_model_path="/fake/model.pvvep",
        pvault_binary="/fake/pvault",
    ).build(_make_system(with_msa=True, with_struct=True, include_bfactor=True))
    default_model.score([SystemInstance([EntityInstance(rep=sub)])])
    assert "--threads" not in captured_default_cmd


def test_end_to_end_scoring_subs_indels_and_modalities() -> None:
    assets = _find_local_pvault_and_weights()
    if assets is None:
        pytest.skip("pvault binary/weights not installed in host test env")
    pvault_bin, weights_path = assets

    single_sub = _WT[:4] + "V" + _WT[5:]
    multi_sub = _WT[:4] + "V" + _WT[5:12] + "A" + _WT[13:]
    deletion = _WT[:10] + _WT[12:]
    gap_encoded_del = _WT[:10] + "--" + _WT[12:]
    insertion = _WT[:10] + "GG" + _WT[10:]
    compound_indel = _WT[:5] + "V" + _WT[6:15] + _WT[18:25] + "GG" + _WT[25:]

    # 1. Pure substitution batch (including WT + duplicate row)
    m_dual = PvaultVepModel(
        vep_model_path=weights_path,
        pvault_binary=pvault_bin,
        modality="auto",
        threads=2,
    ).build(_make_system(with_msa=True, with_struct=True))

    sub_instances = [
        SystemInstance([EntityInstance(rep=s)])
        for s in [_WT, single_sub, multi_sub, single_sub]
    ]
    scored_subs = m_dual.score(sub_instances)
    assert len(scored_subs) == 4
    assert _require_score(scored_subs[0]) == pytest.approx(0.0, abs=1e-9)
    sub1_score = _require_score(scored_subs[1])
    sub2_score = _require_score(scored_subs[2])
    assert sub1_score == pytest.approx(
        _require_score(scored_subs[3]), rel=1e-6, abs=1e-6
    )

    # 2. Mixed sub + indel batch (including gap-encoded deletion parity & compound multi-edit indel)
    mixed_instances = [
        SystemInstance([EntityInstance(rep=s)])
        for s in [
            _WT,
            single_sub,
            multi_sub,
            deletion,
            gap_encoded_del,
            insertion,
            compound_indel,
        ]
    ]
    scored_mixed = m_dual.score(mixed_instances)
    assert len(scored_mixed) == 7
    assert _require_score(scored_mixed[0]) == pytest.approx(0.0, abs=1e-9)
    assert _require_score(scored_mixed[1]) == pytest.approx(
        sub1_score, rel=1e-5, abs=1e-5
    )
    assert _require_score(scored_mixed[2]) == pytest.approx(
        sub2_score, rel=1e-5, abs=1e-5
    )
    assert _require_score(scored_mixed[3]) == pytest.approx(
        _require_score(scored_mixed[4]), rel=1e-6, abs=1e-6
    )
    _require_score(scored_mixed[5])
    _require_score(scored_mixed[6])

    # 3. 3D-only and MSA-only modality fallback
    m_3d = PvaultVepModel(
        vep_model_path=weights_path,
        pvault_binary=pvault_bin,
        modality="auto",
        threads=2,
    ).build(_make_system(with_msa=False, with_struct=True))
    res_3d = m_3d.score([SystemInstance([EntityInstance(rep=single_sub)])])
    _require_score(res_3d[0])

    m_msa = PvaultVepModel(
        vep_model_path=weights_path,
        pvault_binary=pvault_bin,
        modality="auto",
        threads=2,
    ).build(_make_system(with_msa=True, with_struct=False))
    res_msa = m_msa.score([SystemInstance([EntityInstance(rep=single_sub)])])
    msa_score = _require_score(res_msa[0])

    # 4. Absent b_factor regression (proteingym-base .pgdata behavior)
    m_no_bf = PvaultVepModel(
        vep_model_path=weights_path,
        pvault_binary=pvault_bin,
        modality="auto",
        threads=2,
    ).build(_make_system(with_msa=True, with_struct=True, include_bfactor=False))
    assert m_no_bf._effective_pdb_source == "experimental"
    res_no_bf = m_no_bf.score([SystemInstance([EntityInstance(rep=single_sub)])])
    no_bf_score = _require_score(res_no_bf[0])
    assert abs(no_bf_score - msa_score) > 1e-3
