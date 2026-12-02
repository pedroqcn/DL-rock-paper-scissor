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

## First integration milestone

1. Merge the participant split and shared preprocessing. Keep the archive and extracted images under `data/`.
2. Run the baseline on the real train and validation splits. Load its checkpoint in the webcam demo and verify that the displayed move matches the predicted class.
3. Train both conditions with three matched seeds. Freeze the test transformations before running the final test comparison.
