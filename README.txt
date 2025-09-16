# Simple TensorFlow Binary Classifier

This project demonstrates a basic binary classification task using a neural network built with TensorFlow and Keras. The model predicts whether a synthetic customer is a potential client based on their age and income.

-- Project Description

- Goal: Predict if a customer is a potential client (`label = 1`) or not (`label = 0`) using two features: `age` and `income`.
- Data: Artificially generated using NumPy, with labels assigned by a simple rule:  
  - If `age > 30` and `income > 50,000` → label = 1  
  - Otherwise → label = 0

-- Requirements

- Python 3.x
- numpy
- pandas
- scikit-learn
- tensorflow
- matplotlib

Install dependencies with:
```
pip install numpy pandas scikit-learn tensorflow matplotlib
```

-- How to Run

1. Clone the repository or download the script.
2. Run the script:
   ```
   python tensorflowapp.py
   ```

-- Model Architecture

- Input layer: 2 features (`age`, `income`)
- Hidden layers:  
  - Dense layer with 16 units, ReLU activation  
  - Dense layer with 8 units, ReLU activation
- Output layer:  
  - Dense layer with 1 unit, sigmoid activation (for binary classification)

-- Output

- Prints sample data, training/test split shapes, model summary, and evaluation metrics (loss and accuracy).
- Shows predictions vs actual labels for test data.
- Plots training/validation accuracy and loss over epochs.

-- Visualization

The script generates two plots:
- Accuracy plot: Training and validation accuracy per epoch.
- Loss plot: Training and validation loss per epoch.

These help you understand model performance and detect overfitting.

---

*This project is for educational purposes and demonstrates the basics of binary classification with neural networks in TensorFlow.*