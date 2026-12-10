"""Ablation: Turbo-DDCM with the thresholding atom selection replaced by a
random choice of M atoms and signs (same bits, same NFE)."""
import sys

import torch

sys.path.insert(0, "/home/user/method")
import turbo_ddcm as td  # noqa: E402

_calls = {"n": 0}


def select_random(self, timestep, residual, M):
    _calls["n"] += 1
    g = torch.Generator(device="cpu")
    g.manual_seed(self.config.seed * 1_000_003 + int(timestep) * 7919 + _calls["n"])
    M = min(M, self.config.K)
    idx = torch.randperm(self.config.K, generator=g)[:M]
    signs = torch.randint(0, 2, (M,), generator=g).float() * 2 - 1
    return td.canonicalize_selection(idx.to(self.device), signs.to(self.device))


td.GaussianCodebook.select_topM = select_random

if __name__ == "__main__":
    td.main()
