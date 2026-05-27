# OpenCLIP MVTec Research Workspace

[![PyPI](https://img.shields.io/pypi/v/open_clip_torch.svg)](https://pypi.python.org/pypi/open_clip_torch)
[[OpenCLIP paper]](https://arxiv.org/abs/2212.07143) [[Original CLIP paper]](https://arxiv.org/abs/2103.00020)

This repository is a cleaned OpenCLIP workspace for contrastive image-text models and MVTec/MVTec LOCO anomaly-classification experiments.  It keeps the upstream `open_clip_torch` package intact under `src/`, groups project experiments under `experiments/`, and keeps documentation in this single README to avoid scattered notes and duplicated result files.

## What is included

- **Core library**: `src/open_clip/` implements CLIP/CoCa model creation, pretrained checkpoint loading, tokenizers, transforms, and zero-shot helpers.
- **Training entry point**: `src/open_clip_train/` contains the OpenCLIP training loop, distributed helpers, data loaders, schedulers, logging, and zero-shot evaluation.
- **MVTec experiments**: `experiments/mvtec/` contains downstream scripts for MVTec AD and MVTec LOCO category classification, multiclass training, ablations, baseline classifiers, inference-speed checks, HR/FAR evaluation, and Grad-CAM visualization.
- **Figure scripts**: `examples/figures/` contains reproducible scripts for architecture/experiment-scheme diagrams.
- **Tests**: `tests/` contains upstream package tests plus local regression tests.

Generated datasets, checkpoints, logs, visualizations, notebook checkpoints, caches, PDFs, and one-off result JSON/CSV files are intentionally excluded from the repository.

## Repository layout

```text
.
├── README.md                    # single project document
├── pyproject.toml               # package metadata and build config
├── requirements*.txt            # lightweight dependency entry points
├── src/
│   ├── open_clip/               # importable OpenCLIP package
│   └── open_clip_train/         # training CLI and training utilities
├── experiments/
│   └── mvtec/                   # project-specific MVTec experiment scripts
├── examples/
│   └── figures/                 # diagram-generation scripts
├── scripts/                     # upstream large-training shell examples
└── tests/                       # unit/regression tests
```

## Installation

Create a clean environment and install the package in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

For training and tests:

```bash
python -m pip install -e '.[training,test]'
# or use the split requirements files:
python -m pip install -r requirements-training.txt -r requirements-test.txt
```

If a model uses a `timm` image encoder or a Hugging Face text encoder, keep `timm`, `transformers`, and `huggingface-hub` current enough for that model family.

## Quick inference

```python
import torch
from PIL import Image
import open_clip

model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
model.eval()
tokenizer = open_clip.get_tokenizer('ViT-B-32')

image = preprocess(Image.open('docs/CLIP.png')).unsqueeze(0)
text = tokenizer(['a diagram', 'a dog', 'a cat'])

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print(probs)
```

## Pretrained models

List available `(model_name, pretrained_key)` pairs:

```python
import open_clip
print(open_clip.list_pretrained())
```

Load a hosted checkpoint:

```python
model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-H-14-378-quickgelu', pretrained='dfn5b'
)
```

Load a local checkpoint:

```python
model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='/path/to/checkpoint.pt'
)
```

Notes:

- Many older checkpoints require `-quickgelu` model names. Loading QuickGELU weights into a non-QuickGELU config can reduce accuracy.
- Hugging Face checkpoint IDs can also be passed with the `hf-hub:` syntax supported by OpenCLIP.
- Model metadata and pretrained registrations live in `src/open_clip/pretrained.py` and `src/open_clip/model_configs/`.

### Representative pretrained ImageNet zero-shot results

| Model | Data | Resolution | ImageNet zero-shot |
| --- | --- | ---: | ---: |
| ConvNeXt-Base | LAION-2B | 256 | 71.5 |
| ConvNeXt-Large | LAION-2B | 320 | 76.9 |
| ViT-B-16 | DataComp-1B | 224 | 73.5 |
| ViT-L-14 | LAION-2B | 224 | 75.3 |
| ViT-H-14 | LAION-2B | 224 | 78.0 |
| ViT-L-14 | DataComp-1B | 224 | 79.2 |
| ViT-bigG-14 | LAION-2B | 224 | 80.1 |
| ViT-H-14-378-quickgelu | DFN-5B | 378 | 84.4 |
| PE-Core-bigG-14-448 | MetaCLIP-5.4B | 448 | 85.4 |

## Training OpenCLIP

Single-process example:

```bash
python -m open_clip_train.main \
  --save-frequency 1 \
  --zeroshot-frequency 1 \
  --report-to tensorboard \
  --train-data /path/to/train.csv \
  --val-data /path/to/val.csv \
  --csv-img-key filepath \
  --csv-caption-key title \
  --warmup 10000 \
  --batch-size 128 \
  --lr 1e-3 \
  --wd 0.1 \
  --epochs 30 \
  --workers 8 \
  --model RN50
```

Multi-GPU single-node example:

```bash
torchrun --nproc_per_node 4 -m open_clip_train.main \
  --train-data '/data/cc12m/cc12m-train-{0000..2175}.tar' \
  --train-num-samples 10968539 \
  --dataset-type webdataset \
  --batch-size 320 \
  --precision amp \
  --workers 4 \
  --imagenet-val /data/imagenet/validation
```

Useful training flags:

- `--dataset-type webdataset` for `.tar` shards containing matching image/text files.
- Separate multiple data sources with `::`, e.g. `--train-data 'a/{000..999}.tar::b/{000..999}.tar'`.
- `--train-data-upsampling-factors` controls mixture sampling weights.
- `--local-loss --gather-with-grad` reduces distributed contrastive-loss memory pressure.
- `--force-patch-dropout` enables patch dropout for faster ViT training.
- `--resume latest` resumes from the newest checkpoint in a run directory.
- `--save-most-recent` maintains `epoch_latest.pt`; this workspace also falls back to the latest numbered `epoch_N.pt` if that latest symlink/copy is corrupt.
- `--remote-sync s3://bucket/path` backs up logs/checkpoints to S3.

## Evaluation and zero-shot

Evaluate a local checkpoint on ImageNet validation:

```bash
python -m open_clip_train.main \
  --model ViT-B-32 \
  --pretrained /path/to/checkpoint.pt \
  --imagenet-val /path/to/imagenet/val \
  --zeroshot-frequency 1 \
  --batch-size 64
```

Evaluate a hosted pretrained model:

```bash
python -m open_clip_train.main \
  --model ViT-B-32 \
  --pretrained laion2b_s34b_b79k \
  --imagenet-val /path/to/imagenet/val \
  --zeroshot-frequency 1 \
  --batch-size 64
```

## MVTec / MVTec LOCO experiments

All downstream project scripts are under `experiments/mvtec/`. Run them from the repository root so relative paths resolve consistently.

Expected local data layout (not tracked):

```text
datasets/
├── mvtec_ad/
└── mvtec_loco_ad/
```

Main scripts:

| Script | Purpose |
| --- | --- |
| `mvtec_ad_openclip_category.py` | MVTec AD category-level OpenCLIP classification / optional fine-tuning. |
| `mvtec_loco_openclip_category.py` | MVTec LOCO category-level OpenCLIP classification / optional fine-tuning. |
| `mvtec_ad_single_clip_multiclass.py` | MVTec AD mixed multiclass CLIP-head/decoder training. |
| `mvtec_loco_ad_single_clip_multiclass.py` | MVTec LOCO mixed multiclass CLIP-head/decoder training. |
| `mvtec_ad_visualize.py` | Grad-CAM visualization for MVTec AD multiclass checkpoints. |
| `mvtec_loco_ad_visualize.py` | Grad-CAM visualization for MVTec LOCO multiclass checkpoints. |
| `eval_loco_10way_hr_far.py` | LOCO 10-way HR/FAR evaluation. |
| `loco_binary_baselines.py` | ResNet/EfficientNet binary baselines for LOCO. |
| `ablation_splicing_connectors.py` | Splicing-connectors ablations. |
| `constractive_ex.py`, `FPN_compact.py`, `MLP_compact.py`, `temperature.py` | Experimental architecture/loss variants. |

Example:

```bash
python experiments/mvtec/mvtec_loco_ad_single_clip_multiclass.py
python experiments/mvtec/eval_loco_10way_hr_far.py --max-samples 100
python experiments/mvtec/mvtec_loco_ad_visualize.py --max-samples 50
```

Outputs should go to ignored folders such as `logs/`, `visualizations/`, or `*_data/` and should not be committed.

## Figure generation

```bash
python examples/figures/draw_clip_branch_diagrams.py
python examples/figures/draw_chapter2_experiment_scheme.py
```

Generated images are treated as artifacts unless they are intentionally promoted to documentation.

## CLIPA and DataComp notes

CLIPA explores inverse scaling laws for CLIP training: larger encoders can train effectively with shorter image/text token sequences. The implementation supports image resizing / patch dropout and tokenizer-level text masking options used by CLIPA-style experiments. Example CLIPA/CLIPA-v2 shell entry points remain under `scripts/`.

DataComp/CommonPool pretrained models are registered in OpenCLIP across small, medium, large, and xlarge scales. Use `open_clip.list_pretrained()` to inspect the exact model/pretrained keys available in this checkout.

## Testing and quality checks

Install test dependencies first:

```bash
python -m pip install -e '.[test]'
```

Run lightweight checks:

```bash
python -m pytest tests/test_num_shards.py tests/test_zero_shot_eval.py -q
python -m compileall src experiments examples -q
```

Run the full test suite when dependencies and model-download access are available:

```bash
python -m pytest tests -q
```

Regression tests that generate model-output fixtures can modify the working tree temporarily; do not run them while making unrelated edits.

## Project hygiene

Do not commit:

- `datasets/`
- `logs/`, `wandb/`, `results/`, `features/`, `models/`
- checkpoints (`*.pt`, `*.pth`, `*.safetensors`)
- notebook checkpoints, caches, generated CSV/JSON reports, large PDFs, and visualization dumps
- private tokens or environment files

Keep source changes small, tested, and documented in this README when they affect usage.

## License and citation

This project keeps the upstream MIT license. If you use OpenCLIP, cite the upstream project and relevant papers below.

## Acknowledgments

We gratefully acknowledge the Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) for funding this part of work by providing computing time through the John von Neumann Institute for Computing (NIC) on the GCS Supercomputer JUWELS Booster at Jülich Supercomputing Centre (JSC).

## The Team

Current development of this repository is led by [Ross Wightman](https://rwightman.com/), [Romain Beaumont](https://github.com/rom1504), [Cade Gordon](http://cadegordon.io/), and [Vaishaal Shankar](http://vaishaal.com/).

The original version of this repository is from a group of researchers at UW, Google, Stanford, Amazon, Columbia, and Berkeley.

[Gabriel Ilharco*](http://gabrielilharco.com/), [Mitchell Wortsman*](https://mitchellnw.github.io/), [Nicholas Carlini](https://nicholas.carlini.com/), [Rohan Taori](https://www.rohantaori.com/), [Achal Dave](http://www.achaldave.com/), [Vaishaal Shankar](http://vaishaal.com/), [John Miller](https://people.eecs.berkeley.edu/~miller_john/), [Hongseok Namkoong](https://hsnamkoong.github.io/), [Hannaneh Hajishirzi](https://homes.cs.washington.edu/~hannaneh/), [Ali Farhadi](https://homes.cs.washington.edu/~ali/), [Ludwig Schmidt](https://people.csail.mit.edu/ludwigs/)

Special thanks to [Jong Wook Kim](https://jongwook.kim/) and [Alec Radford](https://github.com/Newmu) for help with reproducing CLIP!

## Citing

If you found this repository useful, please consider citing:
```bibtex
@software{ilharco_gabriel_2021_5143773,
  author       = {Ilharco, Gabriel and
                  Wortsman, Mitchell and
                  Wightman, Ross and
                  Gordon, Cade and
                  Carlini, Nicholas and
                  Taori, Rohan and
                  Dave, Achal and
                  Shankar, Vaishaal and
                  Namkoong, Hongseok and
                  Miller, John and
                  Hajishirzi, Hannaneh and
                  Farhadi, Ali and
                  Schmidt, Ludwig},
  title        = {OpenCLIP},
  month        = jul,
  year         = 2021,
  note         = {If you use this software, please cite it as below.},
  publisher    = {Zenodo},
  version      = {0.1},
  doi          = {10.5281/zenodo.5143773},
  url          = {https://doi.org/10.5281/zenodo.5143773}
}
```

```bibtex
@inproceedings{cherti2023reproducible,
  title={Reproducible scaling laws for contrastive language-image learning},
  author={Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={2818--2829},
  year={2023}
}
```

```bibtex
@inproceedings{Radford2021LearningTV,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Alec Radford and Jong Wook Kim and Chris Hallacy and A. Ramesh and Gabriel Goh and Sandhini Agarwal and Girish Sastry and Amanda Askell and Pamela Mishkin and Jack Clark and Gretchen Krueger and Ilya Sutskever},
  booktitle={ICML},
  year={2021}
}
```

```bibtex
@inproceedings{schuhmann2022laionb,
  title={{LAION}-5B: An open large-scale dataset for training next generation image-text models},
  author={Christoph Schuhmann and
          Romain Beaumont and
          Richard Vencu and
          Cade W Gordon and
          Ross Wightman and
          Mehdi Cherti and
          Theo Coombes and
          Aarush Katta and
          Clayton Mullis and
          Mitchell Wortsman and
          Patrick Schramowski and
          Srivatsa R Kundurthy and
          Katherine Crowson and
          Ludwig Schmidt and
          Robert Kaczmarczyk and
          Jenia Jitsev},
  booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year={2022},
  url={https://openreview.net/forum?id=M3Y74vmsMcY}
}
```

[![DOI](https://zenodo.org/badge/390536799.svg)](https://zenodo.org/badge/latestdoi/390536799)
