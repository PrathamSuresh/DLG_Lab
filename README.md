# DLG_Lab
Programs implemented in the DLG lab

## Week 1 - XOR Classification
**Model:** Multi-layer perceptron (one hidden layer of 8 ReLU neurons, sigmoid output)

**What we learnt:** XOR is not linearly separable, so a single neuron cannot solve it. Adding a hidden layer with a non-linear activation lets the network learn it. We also learnt the basic Keras workflow of building, compiling, training and evaluating a model.

## Week 2 - Batch GD vs Mini-Batch SGD
**Model:** Feed-forward network (two hidden layers of 16 ReLU neurons, sigmoid output) on the Two Moons dataset

**What we learnt:** Batch gradient descent updates the weights once per epoch using all the data, while mini-batch SGD makes many smaller, noisier updates. With the same number of epochs, the batch size alone changes how the model trains.

**Assignment:** Deep feed-forward network (54-64-32-16-7, softmax output) written from scratch in NumPy on the Covertype dataset. We learnt how forward and backpropagation work internally, and how to handle multi-class data using one-hot encoding, feature scaling, stratified splits and class weights for imbalanced classes.

## Week 3 - Digit Classification
**Model:** CNN (three convolution layers with max pooling, followed by dense layers) on MNIST

**What we learnt:** Convolution layers pick up local patterns such as edges and shapes, and pooling reduces the image size while keeping the important features. Unlike a plain dense network, a CNN makes use of the 2D structure of the image.

## Week 4 - Object Detection
**Models:** (a) EfficientDet-D0 pre-trained on COCO, (b) VGG16 pre-trained on ImageNet with selective search

**What we learnt:** Object detection finds where an object is as well as what it is. EfficientDet does this in a single pass, while the VGG16 approach classifies many proposed regions separately. We also learnt how confidence thresholds and non-maximum suppression remove weak and duplicate boxes.

## Week 5 - Handwritten Digit Recognition
**Model:** LSTM (128 units, softmax output) on MNIST

**What we learnt:** An image can be treated as a sequence by reading its 28 rows as 28 time steps. The hidden state carries information to the next step, while the cell state holds longer-term information.

## Week 6 - Music Generation
**Model:** Two stacked bidirectional LSTM layers with a time-distributed softmax output, on random note sequences

**What we learnt:** A model can generate a sequence by predicting one note at a time and feeding it back as input. We also learnt that high accuracy can be misleading: the backward pass already sees the next note, so the model scores well even on random data.

**Assignment:** The same task with 40 notes, shorter sequences and 100 LSTM units per layer instead of 128.

## Week 7 - Text Classification
**Model:** Embedding layer with a bidirectional LSTM, for (a) IMDB sentiment and (b) Reuters topics

**What we learnt:** Text has to be converted to integers and padded to a fixed length before training, and embeddings give words a dense, meaningful representation. The same network works for both tasks by changing the output layer and loss: sigmoid for two classes, softmax for many.

**Assignment:** The same type of model for SMS spam detection, evaluated with precision, recall, F1-score and a confusion matrix.

## Week 8 - Image Denoising
**Model:** Denoising autoencoder (784-500-300-100-300-500-784) on MNIST

**What we learnt:** Training on noisy images with the clean images as targets teaches the network to remove noise without needing labels. The small 100-unit bottleneck forces it to keep only the important features.
