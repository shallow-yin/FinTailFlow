# Checkpoint inventory

Current full nine-fold weights and caches are delivered in the `fintailflow-independent-folds-v0.2.0.tar.gz` Release asset. The archive restores each original `runs/independent/foldXX/<run-id>/` directory, including Market, BC, conditional flow, Gate A/B/C and local normalization state. Every run contains its original manifest and SHA256 output map.

The second Release asset, `fintailflow-multimodal-dependencies-v0.2.0.tar.gz`, contains retained multimodal v2/SFT checkpoints and the historical fold00 initialization dependencies. `configs/artifact_manifest.json` lists their canonical paths and hashes; `scripts/manage_artifacts.py restore-links` recreates legacy aliases.

Periodic unused FM snapshots and duplicate latest/final files were removed. Selected FM and SFT weights and the NFT/SFT round checkpoints used in comparisons remain. Old C-pre folds01–08 were superseded by the independent runs and deleted.

C-pre is NFT + Gate B. Current NFT checkpoints embed Gate B; historical loading must use the explicit Gate B file because old NFT metadata embedded Gate C.

Binary weights are excluded from source Git. Release asset URLs and SHA256 are in `configs/release_assets.json`. Raw market data is not bundled.
