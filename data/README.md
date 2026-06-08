# Data Directory — MVTec AD Cable

This project uses **only** the **cable** category from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).

## Raw layout

```
data/raw/cable/
    ├── train/
    │   └── good/          # normal images used for training
    └── test/
        ├── good/          # normal test images (label 0)
        ├── bent_wire/
        ├── cable_swap/
        ├── combined/
        ├── cut_inner_insulation/
        ├── cut_outer_insulation/
        ├── missing_cable/
        ├── missing_wire/
        └── poke_insulation/
```

## Processed layout

After `python scripts/prepare_data.py`:

```
data/processed/cable/
    ├── train/good/        # 85% of original train/good
    ├── val/good/          # 15% of original train/good
    └── test/
        ├── good/
        └── <defect_types>/
```

## Notes

- Only **good** images from `train/good/` are used for autoencoder training.
- Defect labels at test time: `good` → 0, any other folder → 1.
- `data/raw/` and `data/processed/` are gitignored — download cable locally.
