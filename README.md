# Character GPT notes

A small character-level transformer based on Andrej Karpathy’s *Let’s build GPT*. The [original script](small_character_model.py) and the [configurable version](model_cfg.py) train on the included [Tiny Shakespeare corpus](input.txt). The text comes from [Karpathy’s char-rnn repository](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).

## Run a small experiment

With Git and Python 3.12 installed, run the following in a macOS or Linux shell.

```sh
git clone https://github.com/pathak-arya/karpathy_gpt_notes.git
cd karpathy_gpt_notes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.4" numpy
python - <<'PY'
from model_cfg import ModelConfig, TrainConfig, train

model = ModelConfig(block_size=16, n_embedding=32, num_heads=4, n_layers=2)
training = TrainConfig(max_iters=10, batch_size=4, eval_interval=5, eval_iters=2)
train(model, training)
PY
```

Training prints losses and a text sample. Adjust the architecture in `ModelConfig` and the training parameters in `TrainConfig`. Set `TrainConfig(data_path="your_file.txt")` to use another UTF-8 corpus. Both its 90% training split and 10% validation split must contain more characters than `block_size`.

Run `python model_cfg.py` for the full 5,000-step configuration. Run `python test_model_cfg.py` to check the default config against the original on CPU, including the initial weights, outputs and five optimizer steps.
