# Skull Landmark Detection and Alignment

## Setup

1. Clone the source code.

2. Install dependencies:
    ```
    pip install -r requirements.txt
    ```
   Note that all the code in this project was run on an Nvidia RTX 3090 GPU with CUDA 12.2 and Python 3.10.12.

3. Download and extract the [MMLD dataset](https://github.com/ithet1007/mmld_code).

## Usage

1. Audit the dataset to generate data manifests:
    ```
    python -m data.audit_mmld --dataset-root <path>
    ```

2. Generate the canonical template by running the dataset script:
    ```
    python -m data.mmld_dataset
    ```

3. Cache the skull volumes in memory (in `/dev/shm`):
    ```
    python -m data.cache_volumes_shm
    ```
   Check whether the caches are there before every training and evaluation, as they might have gotten erased.

4. You may now initiate training:
    - Pruned Residual 3D U-Net:
        ```
        nohup python -u train.py --run-name <str> --backbone presidualunet3d --epochs 150 > logs/run.log 2>&1 &
        ```
    - Pruned SwinUNETR:
        ```
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -u train.py --run-name <str> --backbone swinunetr --use-checkpoint --batch-size 2 --grad-accum-steps 4 --epochs 150 --curriculum > logs/run.log 2>&1 &
        ```
    - UNETR:
        ```
        nohup python -u train.py --run-name <str> --backbone unetr --epochs 150 > logs/run.log 2>&1 &
        ```
    Use `--aug-mode none` for training a baseline on upright scans. Then, you may use `--init-ckpt <path>` to warm-start the model weights using the ones from the baseline. Don't forget to use `--curriculum`, `--lr <float>`, and `--weight-decay <float>` as well. Checkout `parse_args()` in [train.py](./train.py) for a list of all available arguments and hyperparameters.
5. Evaluate a checkpoint on landmark detection by running:
    ```
    python -m tests.evaluate_checkpoint --ckpt <path> --split [train|val|test] --save-json <path>
    ```
6. Evaluate a checkpoint on alignment by running:
    ```
    python -m tests.evaluate_alignment --ckpt <path> --split [train|val|test] --batch-size <int> --save-json <path>
    ```
   Checkout `main()` in [evaluate_alignment.py](./tests/evaluate_alignment.py) for a complete list of available arguments.

### Extra Usage

- Search for `argparse`'s usage in each script to see the complete list of available arguments for full customization.
- More tests, sanity checkers, and plotters are available under [tests](./tests/).
