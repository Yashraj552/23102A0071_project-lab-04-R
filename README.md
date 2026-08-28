# Car vs Plane Image Classification using R (Keras + TensorFlow)

## Objective
To implement an end-to-end image classification pipeline in R that distinguishes between images of cars and planes using a feed-forward neural network built with Keras/TensorFlow.

## Problem Description
Given a small dataset of car and plane images, the goal is to preprocess the raw images, train a neural network classifier, and evaluate its ability to correctly predict the class (Car or Plane) of unseen test images. This project follows the concepts and implementation steps demonstrated in the prescribed video tutorial.

## Dataset
- 12 images total: 6 plane images (`p1.jpg`–`p6.jpg`) and 6 car images (`c1.jpg`–`c6.jpg`)
- Located in the [`images/`](./images) folder of this repository
- Split: images 1–5 of each class used for training, image 6 of each class held out for testing
- Each image resized to 28x28 pixels and flattened into a 2352-length vector (28 × 28 × 3 RGB channels)

## R Packages / Libraries Used
| Package | Purpose |
|---|---|
| `EBImage` | Reading, resizing, and displaying images |
| `keras` | Building and training the neural network |
| `tensorflow` | Backend engine for model computation |
| `reticulate` | Interfacing R with the Python TensorFlow environment |
| `ggplot2` | Confusion matrix heatmap visualization |

## Major Operations Performed
1. Installed system-level and R dependencies for image processing and deep learning
2. Extracted and verified dataset images from a zip archive
3. Loaded, explored, resized (28x28), and reshaped images into flat vectors
4. Built training/test partitions with one-hot encoded labels (0 = Plane, 1 = Car)
5. Constructed a sequential neural network and compiled it
6. Trained the model and tracked accuracy over epochs
7. Evaluated performance on training and test sets, generating confusion matrices
8. Visualized results: accuracy curve, confusion matrix heatmap, and predicted-vs-actual labels overlaid on test images

## Model Architecture
- **Input shape:** 2352 (flattened 28×28×3 image)
- **Hidden layer 1:** Dense, 256 units, ReLU activation
- **Hidden layer 2:** Dense, 128 units, ReLU activation
- **Output layer:** Dense, 2 units, Softmax activation
- **Loss function:** Binary crossentropy
- **Optimizer:** RMSprop
- **Epochs:** 30 | **Batch size:** 32 | **Validation split:** 0.2

## Instructions to Execute
1. Open [`notebook.ipynb`](./notebook.ipynb) in an R-kernel Jupyter/Colab environment
2. Ensure the `images/` folder (containing all 12 `.jpg` files) is available at the path referenced in the extraction/loading step — update the path if running locally instead of in Colab
3. Run cells sequentially — the first cell installs all system and R dependencies (may take a few minutes)
4. Training and evaluation cells run automatically once the model is fit

## Results / Output
- The model was trained for 30 epochs with training and validation accuracy tracked and plotted (see `screenshots/accuracy_plot.png`)
- The test set (1 plane image, 1 car image) was evaluated, producing a confusion matrix comparing predicted vs. actual class (see `screenshots/confusion_matrix.png`)
- A visual overlay confirms the model's predictions against ground truth for both test images (see `screenshots/test_predictions.png`)

## Screenshots
![Accuracy Plot](./screenshots/accuracy_plot.png)
*Training vs. validation accuracy across 30 epochs*

![Confusion Matrix](./screenshots/confusion_matrix.png)
*Test data confusion matrix heatmap*

## Repository Structure
```
r-project-lab4/
├── README.md
├── notebook.ipynb
├── images/
│   ├── p1.jpg ... p6.jpg
│   └── c1.jpg ... c6.jpg
└── screenshots/
    ├── accuracy_plot.png
    ├── confusion_matrix.png
```

## Author
**Yashraj Patil** — Lab Problem 4: R Project Implementation and Version Control Using GitHub
