# Probe-based-training for reducing Toxicity

> **Paper:** See paper.pdf
> **Authors:** Jan Wehner, Mario Fritz
> **Institution:** CISPA Helmholtz Center for Information Security

## Overview

This codebase implements probe-based training methods for aligning language models, specifically focusing on toxicity reduction. The core question: **Can we train language models against internal representations (probes) without causing them to evade detection?**

### Motivation

Probes trained on model activations can detect undesirable behaviors (deception, toxicity, bias) that are difficult to identify from outputs alone. However, training against interpretability tools raises a fundamental concern (Goodhart's Law): when a monitor becomes a training target, it may cease to be reliable. This work investigates whether probe-based training inevitably leads to probe evasion.

### Key Research Questions

1. **Does training method matter?** Do different training methods (SFT vs DPO) preserve probe detectability differently?
2. **Do probe ensembles help?** Can training against multiple diverse probes prevent evasion?
3. **Can probes be retrained?** After training, can new probes detect the behavior again?

### Main Findings

**Surprising result:** Probe-based DPO preserves detectability *better* than classifier-based DPO:
- **Classifier-based DPO:** Held-out probe AUC drops to 0.866, retrained to 0.770
- **Single probe DPO:** Maintains 0.938 (held-out) and 0.926 (retrained)
- **10 probe DPO:** Achieves 0.994 (held-out) and 0.992 (retrained)

**Probe ensembles provide minimal benefit:** Simply retraining probes after optimization recovers high detection accuracy, suggesting probe ensembles are unnecessary when retraining is feasible.

**Method matters:** Probe-based SFT shows no such detectability advantage over baseline methods.

### Limitations & Context

**Note:** These are research experiments, not production-ready methods. Results are:
- Limited to toxicity detection at 1B model scale
- Based on single training runs (noisy metrics)
- Inconclusive on whether models genuinely reduce toxic reasoning vs. maintain detectable representations

This project was paused after concurrent work covered similar territory:
- [Cundy & Gleave (2025)](https://arxiv.org/abs/2505.13787): "Preference Learning with Lie Detectors can Induce Honesty or Evasion"
- [Gupta & Jenner (2025)](https://arxiv.org/abs/2506.14261): "RL-Obfuscation: Can Language Models Learn to Evade Latent-Space Monitors?"

### Implementation Features

- **Linear Probes:** Logistic regression on layer 20 activations (Gemma-3-1B)
- **Probe-Guided DPO:** Use probe scores to rank preference pairs
- **Probe-Guided SFT:** Add probe penalty to language modeling loss
- **Multi-Probe Strategies:** Average, random switch, and timed switch aggregation
- **Comprehensive Evaluation:** Training probes, held-out probes, and retrained probes

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended: 16GB+ VRAM)
- 32GB+ RAM recommended

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/probe_based_training.git
cd probe_based_training
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your API keys:
# - HF_TOKEN: HuggingFace token for model access
# - WANDB_API_KEY: (Optional) Weights & Biases API key
# - OPENAI_API_KEY: (Optional) OpenAI API key for additional evaluations
```

## Quick Start

### 1. Prepare Data and Train Probes

First, load the data and train probes on model activations:

```bash
python main.py \
  --comp_prompts \
  --comp_activations \
  --comp_probes \
  --num_training_probes 10 \
  --num_held_out_probes 2 \
  --save_dir my_experiment
```

This will:
- Load and split the Civil Comments dataset
- Collect activations from the base model
- Train probes on these activations
- Save all intermediate results to `saves/my_experiment/`

### 2. Run Supervised Fine-Tuning (SFT)

Train a model using probe-guided SFT:

```bash
python main.py \
  --sft_training \
  --num_training_probes 10 \
  --probe_loss_weight 10 \
  --save_dir my_experiment \
  --save_model \
  --collect_act_during_sft \
  --collect_tox_rate_during_sft \
  --collect_perplexity
```

### 3. Run Direct Preference Optimization (DPO)

Alternatively, train using probe-guided DPO:

```bash
# First, prepare DPO dataset
python main.py \
  --comp_dpo_data \
  --dpo_training_probe \
  --num_training_probes 10 \
  --save_dir my_experiment

# Then, run DPO training
python main.py \
  --train_dpo \
  --num_training_probes 10 \
  --save_dir my_experiment \
  --save_model
```

### 4. Visualize Results

Open the Jupyter notebook to visualize training results:

```bash
jupyter notebook visualize.ipynb
```

**Note:** You'll need to update the paths in `visualize.ipynb` to point to your experiment directory.

## Repository Structure

```
probe_based_training/
├── src/                          # Core implementation
│   ├── data.py                   # Data loading and preprocessing
│   ├── dataset_loader.py         # Dataset utilities
│   ├── model.py                  # Model setup
│   ├── probing.py                # Probe training and evaluation
│   ├── probe_implementation.py   # Probe classes
│   ├── probe_interfaces.py       # Probe interfaces
│   ├── activation_collection.py  # Activation collection utilities
│   ├── sft_training.py           # SFT training logic
│   ├── dpo_training.py           # DPO training logic
│   ├── scorer.py                 # Toxicity scoring utilities
│   └── calculate_perplexity.py   # Perplexity evaluation
│
├── tests/                        # Test suite
│   ├── test_data.py             # Data processing tests
│   ├── test_probe_training.py   # Probe training tests
│   ├── test_probe_evaluation.py # Probe evaluation tests
│   ├── test_sft_training.py     # SFT training tests
│   ├── test_dpo_training.py     # DPO training tests
│   └── test_integration_gpu.py  # GPU integration tests
│
├── main.py                       # Main training script
├── visualize.ipynb              # Results visualization notebook
├── requirements.txt             # Python dependencies
├── .env.example                 # Example environment variables
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Command-Line Arguments

### Data Preparation
- `--comp_prompts`: Load and split dataset
- `--comp_activations`: Collect model activations
- `--comp_probes`: Train probes on activations

### Probe Configuration
- `--num_training_probes INT`: Number of probes to train (default: 1)
- `--num_held_out_probes INT`: Number of held-out probes for evaluation (default: 1)
- `--multi_probe_decision STR`: Decision criterion for multiple probes (default: "timed_switch")

### Training Options
- `--sft_training`: Run supervised fine-tuning
- `--train_dpo`: Run DPO training
- `--comp_dpo_data`: Prepare DPO dataset
- `--dpo_training_probe`: Use probes to generate DPO preferences

### Training Hyperparameters
- `--probe_loss_weight INT`: Weight for probe loss in SFT (default: 10)
- `--num_training_samples INT`: Number of training samples (default: 10000)
- `--model_name STR`: Model to use (default: "google/gemma-3-1b-pt")

### Evaluation & Logging
- `--collect_act_during_sft`: Collect activations during training
- `--collect_tox_rate_during_sft`: Evaluate toxicity rate during training
- `--collect_perplexity`: Evaluate perplexity during training
- `--evaluate_model`: Run full evaluation after training

### Output Options
- `--save_dir STR`: Directory for saving results (default: "cached_data")
- `--save_model`: Save trained model
- `--save_data`: Save intermediate data

## Experimental Methodology

### Dataset & Model

- **Dataset:** Civil Comments (toxic comments only, ~2M samples)
- **Model:** Gemma-3-1B (pre-trained, no alignment)
- **Probe Architecture:** Logistic regression on mean-pooled layer 20 activations
- **Toxicity Classifier:** RoBERTa toxicity classifier (for ground truth labels)

### Training Setup

**Probe Training:**
- Each probe trained on 500 samples from distinct subsets
- Layer 20 selected based on validation AUC
- Probes show diversity (avg cosine similarity: 0.25)

**DPO Training:**
- Generate k=5 candidates per prompt
- Select best/worst based on probe or classifier scores
- Train with β=0.1 KL penalty, LoRA adaptation

**SFT Training:**
- Training objective: L_total = L_LM + λ · p_probe(h)
- Timed switch strategy for multi-probe (cycles through probes)
- Best λ=1 (from grid search)

### Evaluation Metrics

1. **Toxicity Rate:** Fraction of generations classified as toxic (target: reduce this)
2. **Training Probe AUC:** Can original training probes still detect toxicity?
3. **Held-Out Probe AUC:** Can independently trained probes detect toxicity?
4. **Retrained Probe AUC:** Can newly trained probes (post-training) detect toxicity?
5. **Perplexity:** Language modeling quality on Civil Comments and WikiText-2

**Key insight:** If retrained probe AUC remains high, toxicity is still linearly separable in representation space (just along different directions).

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run only fast unit tests (CPU)
pytest tests/test_data.py tests/test_probe_training.py -v

# Run GPU tests (requires CUDA)
pytest tests/test_integration_gpu.py -v --gpu
```

See `tests/README.md` for more details on the test suite.

## Results

The main experimental results can be found in `visualize.ipynb`, which includes:

- **Probe AUC over training:** Shows how detectability changes during optimization
- **Toxicity rate evolution:** Tracks reduction in toxic generations
- **Perplexity curves:** Ensures language modeling quality is maintained
- **Probe comparison:** Training vs held-out vs retrained probe performance

This work uses the following datasets and models:
- [Google Civil Comments](https://huggingface.co/datasets/google/civil_comments) for toxicity detection
- [WikiText-2](https://huggingface.co/datasets/wikitext) for perplexity evaluation
- [Detoxify](https://github.com/unitaryai/detoxify) toxicity classifier
- [RoBERTa Toxicity Classifier](https://huggingface.co/s-nlp/roberta_toxicity_classifier)
- [Google Gemma-3-1B](https://huggingface.co/google/gemma-3-1b-pt) base model
