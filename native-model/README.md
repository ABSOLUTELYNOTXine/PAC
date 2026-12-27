# PAC Native RPCM and PAC Lab

This package contains PAC's first trainable predictive model and its initial headless 3D voxel laboratory.

## What is trained

RPCM receives the subject's own normalized sensory observations and the motor action taken from each observation. It recurrently integrates the sequence and predicts the next observation. It also estimates predictive uncertainty and a salience signal based on prediction surprise.

The network starts from random weights. It does not load third-party pretrained weights and is not a language model. It is a learned predictive component, not a complete agent and not evidence of consciousness.

## PAC Lab

The sandbox provides a small 3D voxel world with:
- approximate first-person-like body movement, gravity and collision;
- an 80-degree horizontal visual field with line-of-sight ray samples;
- a central reticle ray used for mining and block placement;
- a small inventory and selected hotbar slot;
- destructible blocks with different action durations;
- placement against the face hit by the central reticle.

The observation packet is 128 floats and the motor/action packet is 12 floats. The schema is versioned. The simulator's full voxel array is never copied into the observation; the model receives only proprioception, current visual rays, central reticle information, inventory and local action feedback.

This is a training laboratory, not a full Minecraft emulator. It can teach generic sensorimotor regularities and prediction of simplified voxel dynamics. Minecraft-specific learning must later come from trajectories collected through the real Forge sensory adapter.

## Generate experience

From this directory:

    PYTHONPATH=src python -m pac_rpcm.sandbox --output data/sandbox_experience.npz --episodes 48 --steps 64 --seed 23

The generator creates independent episodes and records each observation/action/next-observation transition. It uses a simple exploratory data-collection policy that reads only the current observation; it does not have access to the full map when selecting actions.

## Train and evaluate

    PYTHONPATH=src python -m pac_rpcm.training --dataset data/sandbox_experience.npz --output artifacts/rpcm_checkpoint.pt --epochs 4 --batch-size 8 --device cpu

Training holds out whole episodes for evaluation, reports pre-training and post-training evaluation metrics, and saves model dimensions, weights and experiment metadata. An optional --resume checkpoint continues training from previously saved weights.

A single human demonstration is accepted as well; in that case the final chronological portion is held out. This is weaker than a separate-episode test and is clearly marked in the checkpoint metadata.

The PAC Native Model GitHub Actions workflow runs tests, generates sandbox experience, trains RPCM, evaluates it and uploads the checkpoint/data as a separate artifact. A manual run can continue a previous checkpoint by providing the ID of a successful earlier workflow run. Gradle compilation never trains or silently changes model weights.

## Structured human demonstrations

Run:

    PYTHONPATH=src python -m pac_rpcm.lab --checkpoint artifacts/rpcm_checkpoint.pt --output datasets/human_demo.npz

The console lets a human direct the simulated body through observed movement, turning, mining and block placement. When a checkpoint is supplied, it also reports the model's prediction error and salience after each action. The resulting trajectory can be committed under native-model/datasets/ and selected in the manual GitHub Actions workflow using its repository-relative dataset path. The workflow validates that the path stays inside native-model/datasets/ before training.

This is not natural-language conversation. RPCM has no tokenizer, semantic language encoder or text-generation head. Commands are a structured way to demonstrate sensorimotor experience, not a pretend chatbot.

## Tests

    python -m unittest discover -s tests -v
