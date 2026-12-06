"""GridGrasp30K for the DiT: cached Wan2.1 VAE latents + cached Wan2.1 umT5 prompt embeddings (encode_cache.py)."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

DATA = "/sfs/gpfs/tardis/project/sds-rise/ethan/Dataset/GridGrasp30K"


class TextBank:
    """Prompt -> [text_len, 4096] float16, real tokens then zeros (as Wan pads its T5 output)."""

    def __init__(self, root, text_len=64):
        meta = json.load(open(Path(root) / "text_wan21" / "index.json"))
        self.index, self.text_len = meta["index"], text_len
        self.tokens = np.load(Path(root) / "text_wan21" / "tokens.npy", mmap_mode="r")

    def __call__(self, prompt):
        off, n = self.index[prompt]
        out = np.zeros((self.text_len, self.tokens.shape[1]), np.float16)
        n = min(n, self.text_len)
        out[:n] = self.tokens[off:off + n]
        return torch.from_numpy(out)


class GridGraspDataset(Dataset):
    def __init__(self, root=DATA, split="train", text_len=64, groups=False, xyz=False):
        """xyz: also return per-token 3D positions (xyz16/, interaction_aware/scripts/gridgrasp_v2/gg_xyz.py) and keep
        only the videos that have them."""
        self.root, self.groups, self.xyz = Path(root), groups, xyz
        rows = [json.loads(line) for line in open(self.root / "index.jsonl")]
        self.rows = [r for r in rows if r["split"] == split and self.latent_path(r).exists()
                     and (not xyz or self.xyz_path(r).exists())]
        self.text = TextBank(root, text_len)

    def latent_path(self, r):
        return self.root / "latents" / r["video"].split("/")[1] / f"{r['vid']}.npy"

    def xyz_path(self, r):
        return self.root / "xyz16" / r["video"].split("/")[1] / f"{r['vid']}.npz"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        out = {"latent": torch.from_numpy(np.load(self.latent_path(r))),  # float16 [16, 16, 24, 40]
               "text": self.text(r["prompt"]),                              # float16 [text_len, 4096]
               "idx": i}
        if self.groups:  # int8 [16, 12, 20] per DiT token: 1 target, 2 other object, 3 pair target, 0 ignore
            sh = r["video"].split("/")[1]
            out["groups"] = torch.from_numpy(np.load(self.root / "groups16" / sh / f"{r['vid']}.npy"))
        if self.xyz:  # float32 [12, 20, 3] camera-frame xyz of the static scene, bool [16, 12, 20] usable tokens
            z = np.load(self.xyz_path(r))
            out["xyz"], out["xyz_valid"] = torch.from_numpy(z["xyz"]), torch.from_numpy(z["valid"])
        return out


def infinite_loader(ds, batch_size, num_workers=6, rank=0, world_size=1, seed=0):
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True)
    loader = DataLoader(ds, batch_size, sampler=sampler, num_workers=num_workers, drop_last=True,
                        pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1
