"""Object-relative image transitions and chunk credit for WMPO.

Offline training: python object_credit.py --help. See OBJECT_CREDIT.md for schemas.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def coordinates(height, width, like):
    y = torch.linspace(-1, 1, height, device=like.device, dtype=like.dtype)
    x = torch.linspace(-1, 1, width, device=like.device, dtype=like.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def relations(xy):
    """Ordered roles: manipulator (hand or gripper), workpiece, target."""
    hand, part, target = xy.unbind(-2)
    return torch.cat((part - hand, part - target), -1)


class RelationTransition(nn.Module):
    def __init__(self, action_dim=7, hidden=64):
        super().__init__()
        self.detector = nn.Sequential(nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
                                      nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                                      nn.Conv2d(32, 3, 1))
        self.history = nn.GRU(4, hidden, batch_first=True)
        self.commands = nn.GRU(action_dim, hidden, batch_first=True)
        self.delta = nn.Linear(hidden, 4)

    def locate(self, images):
        maps = self.detector(images)
        weights = maps.flatten(2).softmax(dim=-1)
        grid = coordinates(*maps.shape[-2:], maps).reshape(-1, 2)
        return weights @ grid

    def predict(self, xy, actions=None):
        rel = relations(xy)
        _, state = self.history(rel)
        if actions is None:
            # Shared motion readout; Web clips supply no robot commands.
            return rel[:, -1:] + self.delta(state.transpose(0, 1))
        features, _ = self.commands(actions, state)
        return rel[:, -1:] + self.delta(features).cumsum(dim=1)

    def correct(self, images, wanted):
        """Condition the decoded OpenSora frames with a local displacement field."""
        points = self.locate(images)
        hand, part, target = points.unbind(1)
        desired_part = target + wanted[:, 2:]
        desired_hand = desired_part - wanted[:, :2]
        dest = torch.stack((desired_hand, desired_part), dim=1)
        shift = dest - torch.stack((hand, part), dim=1)
        grid = coordinates(*images.shape[-2:], images)
        distance = (grid[None, None] - dest[:, :, None, None]).square().sum(-1)
        weights = (-distance / (2 * 0.18**2)).exp()
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
        field = torch.einsum("bkhw,bkd->bhwd", weights, shift)
        return F.grid_sample(images, grid[None] - field, padding_mode="border", align_corners=True)


def response_loss(imagined, recorded):
    """Axis 1 is the paired perturbation, ordered negative then positive."""
    if imagined.shape != recorded.shape or imagined.ndim < 3 or imagined.shape[1] != 2:
        raise ValueError("Expected paired responses of shape [batch, 2, ...]")
    return F.smooth_l1_loss(imagined[:, 1] - imagined[:, 0],
                            (recorded[:, 1] - recorded[:, 0]).detach())


def add_chunk_credit(advantage, mask, values, token_count, weight):
    """One success estimate per boundary, including both ends of each chunk."""
    if values.ndim != 2 or (values.shape[0], (values.shape[1]-1)*token_count) != advantage.shape:
        raise ValueError("Boundary values and action token dimensions are inconsistent")
    delta = values.diff(dim=1).repeat_interleave(token_count, dim=1)
    return (advantage + weight * delta.to(advantage)) * mask


class VLAResponse(nn.Module):
    """Differentiable mean of the action bins from WMPO's frozen OpenVLA-OFT."""
    def __init__(self, path, instruction, device):
        super().__init__()
        from transformers import AutoProcessor
        from verl.utils.vla_utils.openvla_oft.modeling_prismatic import OpenVLAForActionPrediction
        self.vla = OpenVLAForActionPrediction.from_pretrained(path).to(device).eval().requires_grad_(False)
        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.means = processor.image_processor.means
        self.stds = processor.image_processor.stds
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        ids = processor.tokenizer(prompt, return_tensors="pt").input_ids
        if ids[0, -1].item() != 29871:
            ids = torch.cat((ids, ids.new_tensor([[29871]])), 1)
        self.register_buffer("ids", ids.to(device))
        centers = torch.as_tensor(self.vla.bin_centers, device=device, dtype=torch.float32)
        self.register_buffer("bins", centers[torch.arange(255, -1, -1, device=device).clamp_max(len(centers)-1)])

    def forward(self, images):
        # Square camera images, WMPO's default center crop of 90% image area.
        h, w = images.shape[-2:]
        if h != w:
            raise ValueError("Expected square camera images")
        axis = torch.linspace(-0.9**0.5, 0.9**0.5, 224, device=images.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack((x, y), -1).expand(len(images), -1, -1, -1)
        cropped = F.grid_sample(images, grid, align_corners=True)
        views = [(cropped - images.new_tensor(m)[None, :, None, None]) /
                 images.new_tensor(s)[None, :, None, None] for m, s in zip(self.means, self.stds)]
        ids = self.ids.expand(len(images), -1)
        logits = self.vla(input_ids=ids, attention_mask=torch.ones_like(ids),
                          pixel_values=torch.cat(views, 1).to(self.vla.dtype))
        probs = logits[..., -320:-64].float().softmax(-1)
        return (probs @ self.bins).reshape(len(images), -1, 7)[:, :, :3].mean(1)


def train(args):
    device = torch.device(args.device)
    model = RelationTransition().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    policy = None
    if args.stage == "calibrate":
        if not args.vla or not args.instruction or not args.init:
            raise ValueError("Calibration needs --vla, --instruction and --init")
        policy = VLAResponse(args.vla, args.instruction, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    files = sorted(Path(args.data).glob("*.npz"))
    if not files:
        raise ValueError("Expected one NPZ per training window or matched pair")
    for epoch in range(args.epochs):
        total = 0.0
        for index in torch.randperm(len(files)).tolist():
            with np.load(files[index], allow_pickle=False) as record:
                data = {k: torch.from_numpy(record[k]).float().to(device) for k in record.files}
            if args.stage == "web":
                xy = data["xy"].unsqueeze(0)
                loss = F.smooth_l1_loss(model.predict(xy[:, :-1])[:, 0], relations(xy[:, -1]))
            elif args.stage == "robot":
                xy = data["xy"]
                actions = data["actions"]
                split = len(xy) - len(actions)
                if split < 1 or len(xy) != len(data["images"]):
                    raise ValueError("Need aligned history and one future frame per action")
                detected = model.locate(data["images"] / 255)
                predicted = model.predict(detected[None, :split], actions[None])
                loss = F.smooth_l1_loss(detected, xy) + F.smooth_l1_loss(predicted[0], relations(xy[split:]))
            else:
                history = data["history"] / 255
                paired, time, channels, height, width = history.shape
                if paired != 2:
                    raise ValueError("Expected two matched offset cases")
                xy = model.locate(history.flatten(0, 1)).reshape(paired, time, 3, 2)
                wanted = model.predict(xy, data["actions"])[:, -1]
                corrected = model.correct(data["base"] / 255, wanted)
                with torch.no_grad():
                    target = policy(data["recorded"] / 255)
                loss = response_loss(policy(corrected)[None], target[None])
                loss = loss + F.smooth_l1_loss(wanted, relations(data["next_xy"]))
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss for {files[index]}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch+1} mean loss {total/len(files):.6f}")
    torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["web", "robot", "calibrate"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--init")
    parser.add_argument("--vla")
    parser.add_argument("--instruction")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    train(parser.parse_args())
