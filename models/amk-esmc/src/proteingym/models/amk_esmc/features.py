"""Frozen ESM-C features for the sequence kernel of CytoLex AMK."""

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from .kernel import Features
from .msa import covariates, profile


def _summaries(hidden, positions):
    whole = hidden.mean(0)
    if not positions:
        return whole, whole, whole
    site = hidden[positions].mean(0)
    local = torch.stack(
        [hidden[max(0, i - 8) : i + 9].mean(0) for i in positions]
    ).mean(0)
    return whole, site, local


def _delta(wt, variant, positions):
    parts = []
    for a, b in zip(_summaries(wt, positions), _summaries(variant, positions)):
        parts.extend((a, b, b - a))
    return torch.cat(parts).cpu().numpy()


class Encoder:
    """One local masked LM. No external MSA search or structure inputs."""

    def __init__(self, model_dir, device, batch_size):
        # Use the native HF ESMC loader as in ProteinGym's esmc model card.
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForMaskedLM.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
            )
            .to(device)
            .eval()
        )
        self.device = device
        self.batch_size = batch_size

    def _tokens(self, sequences):
        inputs = self.tokenizer(sequences, return_tensors="pt")
        if inputs["input_ids"].shape[1] != len(sequences[0]) + 2:
            raise ValueError("Expected one token per residue and two boundary tokens")
        return inputs.to(self.device)

    @torch.inference_mode()
    def set_reference(self, wt, rows):
        self.wt = wt
        self.profile = profile(wt, rows)
        self.inputs = self._tokens([wt])
        self.wt_hidden = self.model.esmc(**self.inputs).last_hidden_state[0, 1:-1]
        self.marginals = {}

    def _masked_logits(self, positions):
        missing = sorted(positions.difference(self.marginals))
        for start in range(0, len(missing), self.batch_size):
            sites = missing[start : start + self.batch_size]
            row = torch.arange(len(sites), device=self.device)
            col = torch.tensor(sites, device=self.device) + 1
            ids = self.inputs.input_ids.repeat(len(sites), 1)
            ids[row, col] = self.tokenizer.mask_token_id
            mask = self.inputs.attention_mask.expand_as(ids)
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            self.marginals.update(zip(sites, logits[row, col].float().cpu().numpy()))

    def _side(self, variant, positions):
        side = np.zeros(9)
        for i in positions:
            a, b = self.wt[i], variant[i]
            old, new = self.tokenizer.convert_tokens_to_ids([a, b])
            scores = self.marginals[i]
            side[0] += scores[new] - scores[old]
            side[1:] += covariates(self.profile[i], a, b)
        return side / max(1, len(positions))

    @torch.inference_mode()
    def encode(self, sequences):
        if any(len(seq) != len(self.wt) for seq in sequences):
            raise ValueError("AMK requires fixed-length sequences")
        changes = [
            [i for i, (a, b) in enumerate(zip(self.wt, seq)) if a != b]
            for seq in sequences
        ]
        self._masked_logits({i for sites in changes for i in sites})
        main, side, source, destination = [], [], [], []
        for start in range(0, len(sequences), self.batch_size):
            batch = sequences[start : start + self.batch_size]
            states = self.model.esmc(**self._tokens(batch)).last_hidden_state[:, 1:-1]
            for j, seq in enumerate(batch):
                sites = changes[start + j]
                hidden = states[j] if sites else self.wt_hidden
                main.append(_delta(self.wt_hidden, hidden, sites))
                side.append(self._side(seq, sites))
                source.append("".join(self.wt[i] for i in sites))
                destination.append("".join(seq[i] for i in sites))
        return Features(
            np.stack(main),
            np.stack(side).astype(np.float32),
            np.asarray(source),
            np.asarray(destination),
        )
