import onnxruntime as ort
from pathlib import Path
import numpy as np
from tensorflow.keras.losses import CategoricalCrossentropy
from matplotlib import pyplot as plt
import json

def plot_input(img):
    plt.imshow((img[...,0]*255).astype(np.uint8))

def plot_probabilities(output):
    label_list = [f'{i}-digit' for i in range(10)]
    plt.bar(label_list, output[0])

#load files from disk
file_name = 'input.npy'
input_arr = np.load(f'data/{file_name}')
gt = np.load('data/gt.npy')
expected_output = np.load('data/output.npy')

# prepare input and gt for inference (normalize if needed)
gt_with_batch = gt[None, ...]
input_with_batch = input_arr[None, ...].astype(np.float32)

#load model
onnx_path = Path.cwd().parent / 'model' / 'model.onnx'
ort_session = ort.InferenceSession(str(onnx_path))
onnx_outputs = ort_session.run(None, {ort_session.get_inputs()[0].name: input_with_batch})
output_vec = onnx_outputs[0]

# verify output
assert np.abs(output_vec - expected_output).max() < 1e-4

# Compute loss/metrics or any other metric that is important for you (the model ends in a softmax)
loss_fn = CategoricalCrossentropy(from_logits=False)
loss = loss_fn(gt_with_batch, output_vec)

# Plot inputs and outputs
plot_input(input_arr)
plot_probabilities(output_vec)

# Load metadata for file
with open('data/metadata.json') as f:
    sample_metadata_dict = json.load(f)

# Print all metadata
sample_metadata = sample_metadata_dict[file_name]
print(sample_metadata)