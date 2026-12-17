# Deep Learning

Practicals for the Deep Learning course. Each one ships with its own `spec.md`, `architecture.md`, `tasks.md` and AI-usage rules.

## Practica 1

**Part 1 – Training-log viewer.** A static web page (plain HTML/JS) that loads a training log CSV (`epoch, train_loss, val_loss, train_acc, val_acc`), plots the learning curves, summarises the run and flags anomalies such as overfitting, underfitting, plateaus and divergence. Open `Practica1/Part 1/html-plain/index.html` in a browser; sample logs are in `test-data/`.

**Part 2 – My first neural network.** `practical1.ipynb` builds a multilayer perceptron from scratch (NumPy + `autograd`) and trains it with mini-batch SGD to classify the scikit-learn Digits dataset (10 classes).

## Practica 2

**Conservative LSTM with JAX.** `A1_Phase_B_Individual_Exercise.ipynb` predicts the mass of a water reservoir and compares four LSTMs built with JAX/Flax: a plain baseline, a soft physics-penalty version, a hard mass-balance version and a residual-correction version. It measures how much enforcing the mass balance `m(t+1) = m(t) + r(t) − q(t) − c(t)` helps, including with little training data.
