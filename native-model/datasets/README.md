# PAC Lab demonstration datasets

Place human-collected PAC Lab episodes in this folder as versioned NumPy NPZ files.

Required arrays:
- observations: float32 [episodes, time + 1, 128]
- actions: float32 [episodes, time, 12]
- schema_version: int32 [1], currently 2

Schema v2 encodes each visual ray as five one-hot material flags (none, stone, wood, sand, ore) plus an independent normalized distance. Schema v1 demonstrations are not compatible because the ORE flag could overlap the distance feature; record those demonstrations again instead of relabelling them. All values must be finite and normalized to [-1, 1]. A single demonstration is supported and is split chronologically for evaluation; multiple episodes receive a held-out-episode evaluation split.

Do not include hidden world arrays, server-wide entity lists, spectator data, unseen block inventories, or recipe tables. The training set must contain only the subject's own sensor packets and actions.

Use PAC Lab to create a demonstration:
    PYTHONPATH=src python -m pac_rpcm.lab --checkpoint artifacts/rpcm_checkpoint.pt --output datasets/human_demo.npz

After committing the dataset file, start the PAC Native Model workflow manually and set dataset_path to:
    native-model/datasets/human_demo.npz

To continue from an earlier model, also supply the successful run ID that contains the pac-rpcm-checkpoint artifact. The trainer resumes both model weights and optimiser state.
