# WMPO object-centric action credit prototype

This branch targets the MimicGen square task in WMPO. Three roles are visible in a fixed camera view: the gripper, square nut and target post. On Web clips the hand can take the gripper role. The first version models 2D relative translations. The relative state is [part minus gripper, part minus target] in normalized image coordinates. A shared GRU reads a history of these relations. On robot data a second GRU consumes the normalized command sequence and predicts both relative displacements at every step. The image transition applies these constraints as local warps of the decoded OpenSora frames, then encodes the adjusted frames into the next latent history.

## Offline data

Use one NPZ per window. Store RGB as uint8 CHW, square and in the same camera orientation throughout. Store xy as float in [-1,1] (x right, y down, ordered gripper/part/target). Use only windows where all required roles are visible; role-labelled tracks are supplied externally. Split by entire demonstration/video. Actions use the same seven normalized dimensions as WMPO's world-model input.

| Stage | NPZ arrays |
| --- | --- |
| web | xy [H+1,3,2]. The last observation is the prediction target. |
| robot | xy [H+K,3,2], images [H+K,3,S,S], actions [K,7]. Supervise the visual detector and future relative positions. |
| calibrate | history [2,H,3,S,S], actions [2,K,7], base and recorded [2,3,S,S], next_xy [2,3,2]. The two items carry opposite initial offsets along one axis. For each item, replay its actual first chunk in OpenSora to obtain base; recorded is its observed endpoint. |

Use four history frames and eight robot actions for the published square configuration. Repeat the first history frame when initializing. Supply tracked coordinates, paired executions and cached OpenSora endpoint frames before training. No Web downloads or raw-video tracker are bundled. The calibration CLI uses the frozen OFT action-bin mean over the next chunk's three translation channels; normalized image preprocessing approximates the upstream square, center-cropped path. The calibration objective also anchors predicted relations to the measured endpoint.

```bash
python object_credit.py web --data clips/web --output web.pt
python object_credit.py robot --data clips/square --init web.pt --output square.pt
python object_credit.py calibrate --data clips/pairs --init square.pt --output calibrated.pt \
  --vla ./checkpoint_files/SFT_models/square --instruction "Insert the square into the stick" --device cuda
```

## RL post-training

The square P=128 launch script accepts additional Hydra overrides at the end. From the repository root, after setting up upstream WMPO and its models and data:

```bash
bash examples/mimicgen/square/train_wmpo_128.sh \
  +actor_rollout_ref.rollout.relation_checkpoint="$PWD/calibrated.pt" \
  +actor_rollout_ref.rollout.credit_repeats=2 \
  +algorithm.chunk_credit_weight=0.5
```

For a credit-only comparison omit relation_checkpoint. For a transition-only run provide just that checkpoint. Without options the script uses the upstream GRPO signal. The example weights and sample counts are starting settings.

At each chunk boundary we save the frame, latent history and object history. For each replay we resample actions and world-model noise under the same policy snapshot until the original time limit. Prefix and suffix are concatenated before calling WMPO's original success evaluator. Terminal values come from the already completed rollout. Success-rate differences at successive boundaries are added to the GRPO advantage only for that chunk's valid action tokens. These differences estimate policy-dependent progress. Full-boundary branching costs K*T*(T+1)/2 extra chunk steps for T chunks and K continuations. Log simulation success and credit sign accuracy separately in subsequent experiments.
