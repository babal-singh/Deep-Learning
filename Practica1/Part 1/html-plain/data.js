// Bundled sample training logs.
// They are already in the internal data model (see architecture.md): one object
// per epoch, with accuracies stored as fractions in [0, 1].
// The data lives in a script because a page opened as file:// cannot fetch local files.

const SAMPLE_LOGS = {
  // Healthy run: both losses keep falling and the accuracy gap stays small.
  // It triggers no anomaly.
  default: [
    { epoch: 1,  train_loss: 2.302, val_loss: 2.298, train_acc: 0.112, val_acc: 0.108 },
    { epoch: 2,  train_loss: 1.845, val_loss: 1.902, train_acc: 0.341, val_acc: 0.322 },
    { epoch: 3,  train_loss: 1.412, val_loss: 1.533, train_acc: 0.502, val_acc: 0.471 },
    { epoch: 4,  train_loss: 1.103, val_loss: 1.274, train_acc: 0.618, val_acc: 0.570 },
    { epoch: 5,  train_loss: 0.902, val_loss: 1.121, train_acc: 0.689, val_acc: 0.624 },
    { epoch: 6,  train_loss: 0.768, val_loss: 0.992, train_acc: 0.735, val_acc: 0.668 },
    { epoch: 7,  train_loss: 0.667, val_loss: 0.889, train_acc: 0.770, val_acc: 0.705 },
    { epoch: 8,  train_loss: 0.588, val_loss: 0.806, train_acc: 0.797, val_acc: 0.735 },
    { epoch: 9,  train_loss: 0.525, val_loss: 0.739, train_acc: 0.819, val_acc: 0.760 },
    { epoch: 10, train_loss: 0.474, val_loss: 0.684, train_acc: 0.837, val_acc: 0.781 },
    { epoch: 11, train_loss: 0.432, val_loss: 0.639, train_acc: 0.852, val_acc: 0.798 },
    { epoch: 12, train_loss: 0.397, val_loss: 0.602, train_acc: 0.864, val_acc: 0.812 },
    { epoch: 13, train_loss: 0.368, val_loss: 0.572, train_acc: 0.874, val_acc: 0.823 },
    { epoch: 14, train_loss: 0.344, val_loss: 0.548, train_acc: 0.882, val_acc: 0.832 },
    { epoch: 15, train_loss: 0.324, val_loss: 0.529, train_acc: 0.889, val_acc: 0.839 },
  ],

  // Overfitting: validation loss bottoms out at epoch 14 and then rises while
  // training loss keeps falling. The final accuracy gap is large as well.
  overfitting: [
    { epoch: 1,  train_loss: 2.290, val_loss: 2.301, train_acc: 0.118, val_acc: 0.110 },
    { epoch: 2,  train_loss: 1.720, val_loss: 1.810, train_acc: 0.385, val_acc: 0.352 },
    { epoch: 3,  train_loss: 1.280, val_loss: 1.420, train_acc: 0.548, val_acc: 0.502 },
    { epoch: 4,  train_loss: 0.980, val_loss: 1.150, train_acc: 0.655, val_acc: 0.598 },
    { epoch: 5,  train_loss: 0.780, val_loss: 0.960, train_acc: 0.728, val_acc: 0.662 },
    { epoch: 6,  train_loss: 0.640, val_loss: 0.820, train_acc: 0.779, val_acc: 0.709 },
    { epoch: 7,  train_loss: 0.540, val_loss: 0.715, train_acc: 0.815, val_acc: 0.745 },
    { epoch: 8,  train_loss: 0.462, val_loss: 0.632, train_acc: 0.842, val_acc: 0.773 },
    { epoch: 9,  train_loss: 0.400, val_loss: 0.566, train_acc: 0.864, val_acc: 0.795 },
    { epoch: 10, train_loss: 0.350, val_loss: 0.514, train_acc: 0.882, val_acc: 0.812 },
    { epoch: 11, train_loss: 0.308, val_loss: 0.474, train_acc: 0.897, val_acc: 0.825 },
    { epoch: 12, train_loss: 0.272, val_loss: 0.446, train_acc: 0.910, val_acc: 0.834 },
    { epoch: 13, train_loss: 0.241, val_loss: 0.426, train_acc: 0.921, val_acc: 0.840 },
    { epoch: 14, train_loss: 0.214, val_loss: 0.412, train_acc: 0.931, val_acc: 0.844 },
    { epoch: 15, train_loss: 0.190, val_loss: 0.418, train_acc: 0.940, val_acc: 0.843 },
    { epoch: 16, train_loss: 0.169, val_loss: 0.431, train_acc: 0.948, val_acc: 0.841 },
    { epoch: 17, train_loss: 0.150, val_loss: 0.449, train_acc: 0.955, val_acc: 0.838 },
    { epoch: 18, train_loss: 0.133, val_loss: 0.471, train_acc: 0.961, val_acc: 0.835 },
    { epoch: 19, train_loss: 0.118, val_loss: 0.496, train_acc: 0.967, val_acc: 0.831 },
    { epoch: 20, train_loss: 0.105, val_loss: 0.524, train_acc: 0.972, val_acc: 0.827 },
  ],

  // Underfitting: the model barely learns. Both losses stay close to their
  // first values and training accuracy stays far below 70%.
  underfitting: [
    { epoch: 1,  train_loss: 2.303, val_loss: 2.304, train_acc: 0.101, val_acc: 0.099 },
    { epoch: 2,  train_loss: 2.281, val_loss: 2.286, train_acc: 0.118, val_acc: 0.112 },
    { epoch: 3,  train_loss: 2.262, val_loss: 2.270, train_acc: 0.131, val_acc: 0.124 },
    { epoch: 4,  train_loss: 2.245, val_loss: 2.256, train_acc: 0.143, val_acc: 0.135 },
    { epoch: 5,  train_loss: 2.230, val_loss: 2.244, train_acc: 0.153, val_acc: 0.144 },
    { epoch: 6,  train_loss: 2.217, val_loss: 2.233, train_acc: 0.162, val_acc: 0.152 },
    { epoch: 7,  train_loss: 2.205, val_loss: 2.223, train_acc: 0.170, val_acc: 0.159 },
    { epoch: 8,  train_loss: 2.194, val_loss: 2.214, train_acc: 0.177, val_acc: 0.165 },
    { epoch: 9,  train_loss: 2.184, val_loss: 2.206, train_acc: 0.183, val_acc: 0.171 },
    { epoch: 10, train_loss: 2.175, val_loss: 2.198, train_acc: 0.189, val_acc: 0.176 },
    { epoch: 11, train_loss: 2.166, val_loss: 2.191, train_acc: 0.194, val_acc: 0.181 },
    { epoch: 12, train_loss: 2.158, val_loss: 2.184, train_acc: 0.199, val_acc: 0.185 },
    { epoch: 13, train_loss: 2.150, val_loss: 2.178, train_acc: 0.204, val_acc: 0.189 },
    { epoch: 14, train_loss: 2.143, val_loss: 2.172, train_acc: 0.208, val_acc: 0.193 },
    { epoch: 15, train_loss: 2.136, val_loss: 2.166, train_acc: 0.212, val_acc: 0.197 },
  ],

  // Divergence: training becomes unstable at epoch 4, the losses explode
  // (more than 10 times their first value at epoch 7) and end as Infinity and NaN.
  divergence: [
    { epoch: 1,  train_loss: 2.301, val_loss: 2.305, train_acc: 0.105, val_acc: 0.102 },
    { epoch: 2,  train_loss: 1.950, val_loss: 2.010, train_acc: 0.287, val_acc: 0.270 },
    { epoch: 3,  train_loss: 1.720, val_loss: 1.840, train_acc: 0.371, val_acc: 0.343 },
    { epoch: 4,  train_loss: 1.880, val_loss: 2.150, train_acc: 0.332, val_acc: 0.291 },
    { epoch: 5,  train_loss: 2.940, val_loss: 3.870, train_acc: 0.214, val_acc: 0.186 },
    { epoch: 6,  train_loss: 8.730, val_loss: 12.410, train_acc: 0.127, val_acc: 0.118 },
    { epoch: 7,  train_loss: 47.300, val_loss: 68.900, train_acc: 0.103, val_acc: 0.100 },
    { epoch: 8,  train_loss: 512.600, val_loss: 804.100, train_acc: 0.099, val_acc: 0.101 },
    { epoch: 9,  train_loss: Infinity, val_loss: Infinity, train_acc: 0.100, val_acc: 0.098 },
    { epoch: 10, train_loss: NaN, val_loss: NaN, train_acc: 0.100, val_acc: 0.098 },
    { epoch: 11, train_loss: NaN, val_loss: NaN, train_acc: 0.100, val_acc: 0.098 },
    { epoch: 12, train_loss: NaN, val_loss: NaN, train_acc: 0.100, val_acc: 0.098 },
  ],

  // Plateau: the run converges and validation loss stays within 1% of itself
  // over the last 10 epochs.
  plateau: [
    { epoch: 1,  train_loss: 2.295, val_loss: 2.300, train_acc: 0.115, val_acc: 0.109 },
    { epoch: 2,  train_loss: 1.640, val_loss: 1.720, train_acc: 0.412, val_acc: 0.380 },
    { epoch: 3,  train_loss: 1.180, val_loss: 1.290, train_acc: 0.585, val_acc: 0.542 },
    { epoch: 4,  train_loss: 0.900, val_loss: 1.020, train_acc: 0.682, val_acc: 0.634 },
    { epoch: 5,  train_loss: 0.730, val_loss: 0.860, train_acc: 0.741, val_acc: 0.690 },
    { epoch: 6,  train_loss: 0.630, val_loss: 0.765, train_acc: 0.776, val_acc: 0.722 },
    { epoch: 7,  train_loss: 0.572, val_loss: 0.712, train_acc: 0.796, val_acc: 0.741 },
    { epoch: 8,  train_loss: 0.540, val_loss: 0.684, train_acc: 0.807, val_acc: 0.751 },
    { epoch: 9,  train_loss: 0.522, val_loss: 0.669, train_acc: 0.813, val_acc: 0.756 },
    { epoch: 10, train_loss: 0.512, val_loss: 0.661, train_acc: 0.817, val_acc: 0.759 },
    { epoch: 11, train_loss: 0.506, val_loss: 0.657, train_acc: 0.819, val_acc: 0.760 },
    { epoch: 12, train_loss: 0.503, val_loss: 0.655, train_acc: 0.820, val_acc: 0.761 },
    { epoch: 13, train_loss: 0.501, val_loss: 0.654, train_acc: 0.821, val_acc: 0.761 },
    { epoch: 14, train_loss: 0.500, val_loss: 0.653, train_acc: 0.821, val_acc: 0.762 },
    { epoch: 15, train_loss: 0.499, val_loss: 0.654, train_acc: 0.822, val_acc: 0.761 },
    { epoch: 16, train_loss: 0.498, val_loss: 0.653, train_acc: 0.822, val_acc: 0.762 },
    { epoch: 17, train_loss: 0.498, val_loss: 0.653, train_acc: 0.822, val_acc: 0.762 },
    { epoch: 18, train_loss: 0.497, val_loss: 0.652, train_acc: 0.823, val_acc: 0.762 },
    { epoch: 19, train_loss: 0.497, val_loss: 0.652, train_acc: 0.823, val_acc: 0.762 },
    { epoch: 20, train_loss: 0.496, val_loss: 0.652, train_acc: 0.823, val_acc: 0.762 },
  ],
};

// Name of the sample shown when the page loads. Change it to "overfitting",
// "underfitting", "divergence" or "plateau" to see each anomaly rule at work.
const ACTIVE_SAMPLE = "default";
