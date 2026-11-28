# dfa

Parallel training of fully connected neural networks with Direct Feedback Alignment (DFA), in C with MPI. MSc thesis, FTN Novi Sad, 2022.

With backpropagation, each layer waits for the error from the layer above it. With DFA, the output error goes straight to every layer through fixed random matrices, so the layers can update in parallel. Here each hidden layer is split into blocks across MPI processes, and one extra process holds the output layer and broadcasts the error.

## Run

```
make img_gen                      # MNIST, downscaled to 14×14, written to img/ (Python, TensorFlow, OpenCV)
make main                         # needs mpic++
mpirun -np 8 ./main 100 200 100   # hidden layer sizes
```

One process runs the output layer; the rest are split across the hidden layers. Each process logs to `log/`.

## Contents

- `main.c`: DFA training
- `python/`: earlier prototypes in Python with mpi4py
- `results/`, `dfa-res/`: DFA loss and accuracy per epoch for hidden layers 10-10, 20-20 and 10-10-10
- `bp-res/`: backpropagation baseline
