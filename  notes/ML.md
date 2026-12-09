# Learning ML with tensorgrad

Learn ML **alongside** building the library, not after it.
Each model on the ladder below forces a new feature into tensorgrad.

**Golden rule:** build every model twice, in tensorgrad and in PyTorch, with the same
weights and data. If the losses differ, the bug is in the library.


## Path at a glance

| #   | Stage                   | Model / project                      | tensorgrad needs                         | You learn                             |
| --- | ----------------------- | ------------------------------------ | ---------------------------------------- | ------------------------------------- |
| 0   | Foundations             | (math refresh)                       | none                                     | linear algebra, calculus, probability |
| 1   | Autodiff                | micrograd (scalars)                  | Value, backward                          | chain rule, computation graphs        |
| 2   | Classic regression      | linear and logistic regression       | matmul, sigmoid, MSE, BCE                | gradient descent, loss functions      |
| 3   | First real network      | MLP on MNIST                         | ReLU, softmax, cross-entropy, Adam       | init, overfitting, regularization     |
| 4   | Language modeling       | makemore: bigram, then MLP           | embeddings, sampling, batching           | next-token prediction, perplexity     |
| 5   | Training health         | makemore: BatchNorm, manual backprop | batchnorm, hand-written gradients        | activation and gradient statistics    |
| 6   | Vision                  | CNN on MNIST/CIFAR-10                | conv2d (im2col + matmul), pooling        | inductive bias, data augmentation     |
| 7   | Sequences               | RNN / LSTM                           | backprop through time, gradient clipping | exploding and vanishing gradients     |
| 8   | Transformers (capstone) | small GPT on Tiny Shakespeare        | layer norm, attention, causal mask       | the architecture behind modern ML     |


---

## Stage 0: foundations (as needed, not up front)

- Linear algebra: vectors, matrices, matmul, transpose, shapes
- Calculus: derivatives, chain rule, partial derivatives, gradients
- Probability: distributions, expectation, softmax, log-likelihood
- Learn them **just in time**: when a stage needs something, look it up then


## Stage 1: autodiff

- Watch the micrograd lecture and build the scalar `Value` engine yourself
- Then generalize to tensorgrad Phase 1 (n-dimensional `Tensor`)
- **Done when:** gradients match finite differences and PyTorch


## Stage 2: linear and logistic regression

- Fit a line (MSE), then classify two clusters (BCE)
- Plot the loss curve, and try different learning rates
- **Lesson:** almost all of ML is "define a loss, follow the gradient"


## Stage 3: MLP on MNIST

- 784, then 128, then 10, with ReLU and cross-entropy, trained with SGD, then Adam
- Experiments: initialization (Kaiming), weight decay, dropout, train vs. test accuracy
- **Done when:** about 97% test accuracy, with the loss matching PyTorch


## Stage 4–5: makemore

Follow Karpathy's makemore lectures, but use tensorgrad:

1. Bigram (counting), then bigram as a neural net
2. MLP with character embeddings (Bengio 2003)
3. BatchNorm, and diagnosing activations and gradients
4. **Manual backprop** through the whole network (great practice for library work)
5. WaveNet-style hierarchical model

- **Done when:** generated names sound plausible, and the validation loss matches the lecture


## Stage 6: CNNs

- Implement conv2d with im2col + matmul (it reuses the fast matmul from Phase 3)
- LeNet-style network on MNIST, then a small CNN on CIFAR-10
- **Lesson:** why architecture matters (compare CNN vs. MLP parameter count and accuracy)


## Stage 7: RNN / LSTM

- Character-level RNN on Tiny Shakespeare
- See exploding gradients happen, then fix them with clipping; then an LSTM
- **Lesson:** why transformers replaced RNNs


## Stage 8: small GPT (capstone)

- Follow "Let's build GPT", then nanoGPT, in tensorgrad
- Token + positional embeddings, then causal self-attention, MLP and layer norm, stacked as blocks
- Train on Tiny Shakespeare on the CPU (later on the GPU, in Phase 5 of the tensorgrad repo's `notes/NOTE.md`)
- **Done when:** it generates Shakespeare-like text, with the loss matching nanoGPT's small config


## Alongside (not in tensorgrad)

- Classical ML (decision trees, random forests, k-means, SVMs): use scikit-learn,
  since autodiff doesn't help there
- Read the original paper for each stage after implementing it, not before


## Habits

- Keep an experiment log: what you changed, the loss before and after, and why
- Always look at the loss curve, and overfit one batch first to catch bugs
- Check every new op against PyTorch before training with it


---

## Resources

### Courses and lectures
- Karpathy, *Neural Networks: Zero to Hero*: https://karpathy.ai/zero-to-hero.html
- 3Blue1Brown, *Neural Networks* series: https://www.3blue1brown.com/topics/neural-networks
- Stanford CS231n (CNNs for visual recognition), notes: https://cs231n.github.io/
- fast.ai, *Practical Deep Learning*: https://course.fast.ai/
- Andrew Ng, *Machine Learning Specialization*: https://www.coursera.org/specializations/machine-learning-introduction

### Code to learn from
- micrograd: https://github.com/karpathy/micrograd
- makemore: https://github.com/karpathy/makemore
- nanoGPT: https://github.com/karpathy/nanoGPT
- minitorch (build-your-own-torch course): https://minitorch.github.io/
- tinygrad: https://github.com/tinygrad/tinygrad

### Books
- *Dive into Deep Learning* (free, with code): https://d2l.ai/
- Goodfellow, Bengio, Courville, *Deep Learning*: https://www.deeplearningbook.org/
- *Mathematics for Machine Learning*: https://mml-book.github.io/
- *An Introduction to Statistical Learning* (classical ML): https://www.statlearning.com/

### Explainers
- Colah, *Understanding LSTM Networks*: https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/

### Papers (read after implementing each stage)
- Bengio et al. 2003, *A Neural Probabilistic Language Model*: https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf
- He et al. 2015, *Delving Deep into Rectifiers* (Kaiming init): https://arxiv.org/abs/1502.01852
- Ioffe & Szegedy 2015, *Batch Normalization*: https://arxiv.org/abs/1502.03167
- Kingma & Ba 2014, *Adam*: https://arxiv.org/abs/1412.6980
- Ba et al. 2016, *Layer Normalization*: https://arxiv.org/abs/1607.06450
- Vaswani et al. 2017, *Attention Is All You Need*: https://arxiv.org/abs/1706.03762

### Datasets
- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- Tiny Shakespeare: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- Names dataset (makemore): https://github.com/karpathy/makemore/blob/master/names.txt
- MNIST: available through `torchvision.datasets.MNIST`, or mirrors on Hugging Face

### Tools
- PyTorch (the reference for checking): https://pytorch.org/
- scikit-learn (classical ML): https://scikit-learn.org/
