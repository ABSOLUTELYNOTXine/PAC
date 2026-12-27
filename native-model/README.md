# PAC Native Cognitive Architecture

This package contains PACBrain, the integrated recurrent cognitive architecture, PAC Lab, and the reproducible training pipeline.

## PACBrain v0.2

PACBrain contains separate learned encoders and recurrent states for self/body, visible world, central reticle and immediate action feedback.

Four streams compete for a limited global workspace. A bounded differentiable associative memory stores and retrieves latent episodes. Separate recurrent processes maintain self, world and integrated state. Prediction, uncertainty and surprise/salience heads learn from next-observation outcomes. Counterfactual prediction can compare several candidate motor actions without committing the subject's memory state.

The prediction head is residual: it starts at the persistence baseline and learns changes from action-conditioned evidence, rather than having to reconstruct every unchanged feature from scratch. The model supports export/restore of an individual subject's recurrent state and associative memory. Every subject receives a separate state object. Weights may be shared as a starting architecture, but autobiographical state and personal experience remain private.

This is a research prototype of integrated cognitive mechanisms. It does not prove subjective consciousness and does not yet have a language model or autonomous high-level intentions.

## PAC Lab

The headless 3D voxel sandbox provides approximate player-like movement, collision, an 80-degree horizontal visual field, occlusion-aware rays, a central reticle, a small inventory, multi-step mining and face-based block placement.

The PAC Lab sensory schema v2 contains 128 observation features and 12 motor features. Each six-value ray uses five mutually exclusive flags (no hit, stone, wood, sand, ore) followed by a separate normalized distance. In schema v1, the ORE flag shared the distance slot; v1 datasets and checkpoints are therefore rejected and must be regenerated. The simulator's full world array is never sent to the learner.

PAC Lab now supports five geometry families: divider, cross, rooms, maze and open. The standard workflow trains on divider/cross/rooms (48 episodes × 64 actions) and evaluates on maze/open (20 episodes × 64 actions), with family identities stored in dataset metadata. The earlier schema v1 run reported OOD MSE 0.024044 against a persistence baseline of 0.027477. That measurement belongs to the old ray encoding and is historical only. After the schema v2 correction and fresh training, the 12-epoch OOD run reported MSE 0.025681 against a persistence baseline of 0.029058 (about 11.6% lower) on held-out maze/open layouts. This remains a geometry-transfer result inside the simplified PAC Lab simulator, not Minecraft transfer or proof of understanding.

## Run tests

    PYTHONPATH=src python -m unittest discover -s tests -v

## Generate experience

    PYTHONPATH=src python -m pac_rpcm.sandbox --output artifacts/pac_experience.npz --episodes 48 --steps 64 --seed 43 --layouts divider cross rooms
    PYTHONPATH=src python -m pac_rpcm.sandbox --output artifacts/pac_ood_evaluation.npz --episodes 20 --steps 64 --seed 1043 --layouts maze open

## Train PACBrain

    PYTHONPATH=src python -m pac_rpcm.brain_training --dataset artifacts/pac_experience.npz --evaluation-dataset artifacts/pac_ood_evaluation.npz --output artifacts/pac_brain_checkpoint.pt --epochs 6 --batch-size 6 --device cpu

Training holds out complete episodes where possible and reports both model MSE and a simple persistence baseline. When an independent evaluation dataset is supplied, it also reports a separate out-of-distribution score. Declared map-family overlap is rejected. The checkpoint includes weights, optimiser state, dimensions, schema version, training metadata and evaluation metrics. A later run can resume both weights and optimiser state.

A falling training loss is not sufficient evidence of generalisation. Evaluate with unseen seeds and layouts.

## Interact and demonstrate

    PYTHONPATH=src python -m pac_rpcm.brain_lab --checkpoint artifacts/pac_brain_checkpoint.pt --output datasets/brain_demo.npz

The console accepts structured actions and reports prediction error, workspace allocations, recalled-memory magnitude and predictions for alternative actions. It is not natural-language conversation. The current model has no tokenizer, semantic language parser or text-generation head.

Commit recorded demonstrations inside native-model/datasets/ and pass the repository path to the PAC Brain Training workflow.

## Training workflow

The separate workflow runs unit tests, generates or loads perspective-limited experience, trains PACBrain, evaluates it on held-out episodes, and uploads a versioned checkpoint plus dataset as a 30-day artifact.

Gradle compilation does not train or silently change model weights.
