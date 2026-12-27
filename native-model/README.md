# PAC Native RPCM — first trainable component

This package contains the first PAC-owned trainable neural component. The model is initialized randomly and trained from scratch. It does not load pretrained weights and is not a language model.

## What it learns

Given a sequence of normalized subject observations and the motor actions applied from each observation, RPCM recurrently integrates the sequence and predicts the next observation. It also estimates predictive uncertainty and a salience signal based on prediction surprise.

The model currently does not choose high-level goals, generate natural language, control a Minecraft body, or prove consciousness. Its role is a learned predictive component inside a larger recurrent cognitive architecture.

## Data contract

Training data is a NumPy NPZ containing:

- observations: float32 array [samples, time + 1, observation_features].
- actions: float32 array [samples, time, action_features].

All features must be finite and normalized to [-1, 1]. Each action at time t is the action taken from observation t toward observation t+1.

Do not write omniscient server state into these trajectories. The Minecraft sensor adapter must provide only information the individual subject actually perceived, including 80-degree vision/occlusion limits and centre-reticle aim evidence.

## Smoke test

Run from this directory with python -m unittest discover -s tests -v.

The predictive-learning test uses a synthetic toy dynamical system only to verify that gradients reduce prediction error. It is not Minecraft training data and must not be presented as learned world knowledge.

## Training a Minecraft dataset

Run:
PYTHONPATH=src python -m pac_rpcm.training --dataset path/to/pac_trajectories.npz --output rpcm_checkpoint.pt --epochs 10 --batch-size 32 --device auto

The checkpoint is PAC-trained model state. It must be kept separate from each subject's private recurrent state and episodic memory.
