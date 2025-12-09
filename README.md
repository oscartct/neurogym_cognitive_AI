# Cognitive AI – Biologically Inspired Multi-Task Recurrent Networks

This repo contains code and analysis for my **Cognitive Artificial Intelligence** coursework.  
It focuses on **biologically inspired recurrent neural networks** trained on **NeuroGym** tasks, with an emphasis on:

- single-task vs multi-task training  
- brain-inspired architectural constraints (Dale’s law, multi-timescale units, XdG gating)  
- detailed hidden-state analysis inspired by Yang et al. (2019)

---

## Repository structure

The core of the project is two Jupyter notebooks:

### 1. Single-task “bio” RNN on ContextDecisionMaking

**Notebook 1** (single-task analysis) trains and analyses two models on the NeuroGym `ContextDecisionMaking-v0` task:

- A **baseline leaky RNN**
- A more **biologically inspired model** with:
  - Dale’s law–like excitatory/inhibitory structure
  - Multiple time constants (fast/slow units; “multi-tau”)

The notebook includes:

- Training and evaluation on the ContextDependentDecisionMaking task  
- **Unit-level analysis** (tuning of individual neurons)  
- **Population-level analysis** (activity across the whole recurrent layer)  
- **PSTH-style plots** aligned to task epochs  
- **Decision variable analysis** (how the network builds up evidence)  
- **PCA trajectories** to visualise low-dimensional dynamics across conditions  

This notebook is about understanding **how** a more “brain-like” RNN solves a single cognitive task.

---

### 2. Multi-task leaky RNNs on 6 NeuroGym tasks (Baseline vs XdG)

**Notebook 2** (multi-task analysis) trains and analyses two six-task models:

- A **baseline multi-task leaky RNN** with fully shared neurons  
- An **XdG-gated multi-task leaky RNN**, where each task gates a sparse subset of hidden units  
  (context-dependent gating inspired by prefrontal cortex & continual learning work)

Both models are trained on 6 NeuroGym tasks:

- Context-dependent decision making (`ContextDecisionMaking-v0`, CDM)  
- Delay match to sample (`DelayMatchSample-v0`, DMS)  
- Perceptual decision making (`PerceptualDecisionMaking-v0`, PDM)  
- GoNogo (`GoNogo-v0`, GNG)  
- Delay match to category (`DelayMatchCategory-v0`, DMC)  
- Ready–Set–Go timing (`ReadySetGo-v0`, RSG)

The notebook includes:

- Balanced multi-task training loops (shared input, context one-hot, weighted MSE)
- Behavioural evaluation:
  - overall token accuracy  
  - decision-window accuracy  
  - trial-level (final timestep) accuracy  
- **Yang et al.–style hidden representation analysis**, for both baseline and XdG models:
  - Task variance matrix (per neuron × per task)
  - Neuron–task variance heatmaps
  - Histogram of “number of tasks per neuron” (mixed vs modular coding)
  - Task–task similarity matrices (clustering into task families)

This notebook compares **shared vs gated** multi-task representations and shows how XdG pushes the network towards more **modular, task-specific subnetworks**.

---

## Dependencies

Main Python libraries used:

- `neurogym`
- `numpy`
- `torch` (PyTorch)
- `matplotlib`

Install (example):

```bash
pip install neurogym numpy torch matplotlib
