# Mario Kart FSD

A solo, early work-in-progress project that trains an end-to-end driving agent for Mario Kart 8 Deluxe on the Eden emulator.

## Status

This project is still in its early stages. The agent can complete one course on its own and almost finishes a second. It currently learns only to steer; while the agent is driving, the throttle is held down and it does not drift.

## Demo

<!-- DEMO PLACEHOLDER: save a gameplay GIF as docs/demo.gif, then remove the placeholder line below. -->
**Placeholder:** save a demo GIF as `docs/demo.gif` and replace this line with `![Demo](docs/demo.gif)`.

## How it works

The agent learns by imitation: a convolutional neural network maps a single captured game frame directly to a steering value.

### 1. Recording

[`recording.py`](recording.py) captures the Eden window at a target rate of 15 Hz while a person drives with a Pro Controller. Each frame is cropped and saved as a PNG, alongside the left-stick steering value. Throttle and drift inputs are also logged, but training does not use them. Each run is stored in `dataset/run_NNN/` with a `frames/` directory and a `labels.csv` file.

### 2. Training

[`train.py`](train.py) resizes each frame to 200 × 66 pixels and trains a PilotNet-style CNN in PyTorch on a CUDA GPU. The network has five convolutional layers followed by three fully connected layers, and its output passes through a tanh function to produce a steering value between -1 and 1.

- Training runs for 40 epochs with the Adam optimizer and mean squared error loss. The full dataset is loaded into GPU memory.
- Mixed-precision training uses bf16 autocast when the GPU supports it, and falls back to fp32 otherwise.
- Two complete races, `run_014` and `run_015`, are held out for validation so that adjacent frames from the same race do not appear in both sets.
- The checkpoint with the lowest validation loss is saved to `pilot_best.pt`.

### 3. Autonomous driving

[`play.py`](play.py) loads `pilot_best.pt` and runs at a target rate of 15 Hz, using the same cropping and resizing as training. It sends steering commands to Eden through a virtual Xbox 360 controller created with `vgamepad`, while holding the throttle. Inference uses CUDA when available and CPU otherwise.

### 4. DAgger corrections

While the agent is driving, the player can hold R and steer manually to correct it. During these interventions, the captured frames and the human steering values are saved to `dataset/dagger_NNN/`. The next training run automatically adds all `dagger_` runs to the training set; validation remains limited to the held-out human-driven races.

## Setup

The project runs on Windows with an NVIDIA RTX 50-series GPU, the Eden emulator, and a Pro Controller. Run the following commands in PowerShell from the repository root.

To create a virtual environment for a new checkout:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 13 wheels of PyTorch and torchvision from pytorch.org, which the RTX 50-series (Blackwell) GPUs require. Training exits if CUDA is not available.

Pair the Pro Controller before recording or playing. `recording.py` and `play.py` find the emulator window by the `WINDOW_TITLE` constant and crop it with `CROP`; update both constants in both files if the emulator window title or layout differs. If a different controller is used, `buttonindices.py` prints the axes and button states of the first connected controller so the button indices can be checked.

## Usage

Run the scripts from the repository root without command-line arguments. Dataset paths, hyperparameters, and capture settings are constants in each script.

### 1. Record

Start Eden, launch Mario Kart 8 Deluxe, and run:

```powershell
python recording.py
```

Hold the gas on the track and click L3 to start recording. Click L3 again to stop the run. Repeat for additional runs, then press Ctrl+C to exit.

### 2. Train

```powershell
python train.py
```

By default, training expects `dataset/run_014` and `dataset/run_015` for validation. To use different races, edit `VAL_RUNS` in `train.py`. Training uses a batch size of 512 and drops incomplete training batches, so the training set needs at least 512 frames.

### 3. Play

Close Eden, then start the agent script:

```powershell
python play.py
```

The script creates the virtual controller first and waits for the emulator window. Start Eden afterwards, because Eden may fail to pass input to the game if it was started before the virtual controller. Then:

1. In Eden, go to **Controls → Player 1** and set **Input Device** to **Xbox 360 Controller**. Leave the Pro Controller unselected for Player 1.
2. Turn off **Pause emulation when in background**.
3. Focus the race and click L3 on the Pro Controller to start the agent.

### 4. Retrain

Run `python train.py` again to include any recorded corrections in training, then rerun `python play.py` to use the new checkpoint.

## Controls

| Input | Recording (`recording.py`) | Playing (`play.py`) |
| --- | --- | --- |
| L3 (left stick click) | Start a new run, or stop the current run | Start the agent |
| Hold R (right bumper) | No effect | Take over steering and record corrections |
| Left stick | Steer | Steer while holding R |
| Ctrl+C | Exit the script | Stop the agent and reset the virtual controller |

## Roadmap

- Try stacking multiple frames as model input. `train.py` defines `STACK = 1`, with a comment about setting it to 4 later; the current model uses a single frame.

## Files

| File | Purpose |
| --- | --- |
| `recording.py` | Records human driving frames and control labels |
| `train.py` | Trains the steering model and saves the best checkpoint |
| `play.py` | Runs the trained model and records manual corrections |
| `buttonindices.py` | Prints controller axis and button values for checking mappings |
| `requirements.txt` | Python dependencies |
