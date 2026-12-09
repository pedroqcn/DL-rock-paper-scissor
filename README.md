# Webcam Rock Paper Scissors

Train a CNN to recognize hand gestures and compare how two training setups handle dim light and background clutter. The webcam demo uses the classifier to play rock paper scissors.

## Parallel work

Start each branch from the same updated `main`. Open a pull request for each branch so teammates can review the code and test the handoffs.

| Owner | Branch | First task | Handoff |
|---|---|---|---|
| Andi | `data-preprocessing` | Match images to annotations in the HaGRID release asset, select 1,500 per gesture, and create a reproducible 70/15/15 participant split. | Split manifest, participant overlap check, and shared image preprocessing. |
| Pedro | `cnn-training` | Write the baseline training loop and exercise it on synthetic batches. | One baseline checkpoint selected on clean validation macro-F1. |
| Darius | `webcam-evaluation` | Build webcam capture and game scoring with a stub predictor. Define the test conditions and write the evaluation code. | A playable demo and evaluation of the trained checkpoints on clean and shifted test images. |

## Shared interfaces

- The class order is **rock** (HaGRID `fist`, 0), **paper** (`palm`, 1), and **scissors** (`peace`, 2).
- The split generator writes `data/split.csv` with `image_path`, `participant_id`, `label`, `split`, `x`, `y`, `width`, and `height`. Resolve image paths relative to the extracted HaGRID root. Use integer labels, `train`/`val`/`test` splits, and normalized bounding boxes in the original image. Track the generator and seed in Git so everyone can reproduce the manifest from the release asset.
- The shared preprocessing resizes a square RGB crop to 128 × 128 and converts it to a float tensor in channel-first order. Apply RGB channel means and standard deviations from clean training crops scaled to [0, 1]. For the webcam, use the on-screen square as the crop. For dataset images, use a padded square around the annotated hand and retain the box coordinates within the crop so clutter can be applied outside the hand.
- The model takes an `N × 3 × 128 × 128` tensor and returns `N × 3` logits in the shared class order. Save PyTorch checkpoints with `model_state_dict`, `class_names`, `mean`, and `std`. Use the saved statistics when loading a checkpoint for evaluation or the demo.

## Baseline training

Run `python3 train.py --smoke` with PyTorch installed to check training and checkpoint reload on synthetic inputs. For real training, pass re-iterable PyTorch loaders that yield `(images, labels)` from the train and clean validation splits to `train_baseline()`. Use batch size 64, shuffle the training loader, and pass in the normalization statistics used by both loaders. The loop applies horizontal flips to training batches and writes `best.pt` and `history.csv` in a new directory under `runs/`.

Once `data/split.csv` is available, run the baseline from the repository root with PyTorch, NumPy and Pillow installed:

```sh
python3 train.py --manifest data/split.csv --seed 42
```

The default image root is `data/hagrid-sample-30k-384p`. Set `--data-root` if the manifest paths are relative to a different directory. The loader computes RGB statistics on clean training crops and uses those statistics for validation. The square crop defaults to 10% padding per side around the longer box edge. Match `--crop-padding` across experiments. Results go to `runs/baseline-42/`. Set `--device mps` to use an available Apple GPU.

## First integration milestone

1. Merge the participant split and shared preprocessing. Keep the archive and extracted images under `data/`.
2. Run the baseline on the real train and validation splits. Load its checkpoint in the webcam demo and verify that the displayed move matches the predicted class.
3. Train both conditions with three matched seeds. Freeze the test transformations before running the final test comparison.

## Merged local training

Run `train_local.py` in VS Code to train with both local sources. It uses the existing HaGRID participant manifest and adds unique PNGs from `data/dataset2.zip` to training. The saved epoch-12 baseline provides the convolution weights and RGB normalization. The trainer freezes those weights and learns a new classifier over a 4 × 4 grid of features. Training progress appears after feature extraction. Each epoch reports accuracy and macro-F1 on the original HaGRID validation participants.

The best checkpoint and epoch history are saved under `runs/merged-spatial-42-*/`. Load these checkpoints with `SpatialGestureCNN` from `model.py` and the saved normalization values. The original baseline checkpoints use `GestureCNN`.
