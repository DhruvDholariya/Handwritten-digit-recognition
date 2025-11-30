"""
PROJECT 1: HANDWRITTEN DIGIT RECOGNITION USING NEURAL NETWORK
Author: ML Projects Collection
Date: 2025

AIM:
To build an artificial neural network model that can accurately recognize 
handwritten digits (0-9) using machine learning techniques.

TECHNOLOGIES USED:
- Python 3.x
- scikit-learn (Neural Network - MLPClassifier)
- NumPy (Numerical computations)
- Matplotlib & Seaborn (Visualization)
- Pandas (Data handling)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and preprocess the digits dataset"""
    print("="*70)
    print("LOADING HANDWRITTEN DIGITS DATASET")
    print("="*70)

    # Load digits dataset (8x8 images of digits 0-9)
    digits = load_digits()
    X = digits.data  # Features (64 pixels per image)
    y = digits.target  # Labels (0-9)

    print(f"\nDataset Information:")
    print(f"- Total samples: {X.shape[0]}")
    print(f"- Features per sample: {X.shape[1]}")
    print(f"- Number of classes: {len(np.unique(y))}")
    print(f"- Image shape: 8x8 pixels")

    return X, y, digits

def split_and_normalize_data(X, y):
    """Split dataset into training and testing sets, then normalize"""
    # Split with stratification to maintain class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalize features using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nData Split:")
    print(f"- Training samples: {X_train.shape[0]}")
    print(f"- Testing samples: {X_test.shape[0]}")

    return X_train_scaled, X_test_scaled, y_train, y_test

def build_and_train_model(X_train, y_train):
    """Build and train the neural network model"""
    print("\n" + "="*70)
    print("BUILDING MULTI-LAYER PERCEPTRON NEURAL NETWORK")
    print("="*70)

    # Create MLPClassifier with 3 hidden layers
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),  # 3 hidden layers
        activation='relu',                  # ReLU activation function
        solver='adam',                      # Adam optimizer
        max_iter=100,                       # Maximum iterations
        random_state=42,                    # For reproducibility
        verbose=True                        # Show training progress
    )

    print("\nModel Configuration:")
    print("- Hidden Layers: (128, 64, 32)")
    print("- Activation: ReLU")
    print("- Optimizer: Adam")
    print("- Max Iterations: 100")

    print("\nTraining Model...")
    print("-"*70)
    model.fit(X_train, y_train)

    return model

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Evaluate model performance"""
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate accuracies
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print(f"\nPerformance Metrics:")
    print(f"- Training Accuracy: {train_accuracy*100:.2f}%")
    print(f"- Testing Accuracy: {test_accuracy*100:.2f}%")

    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    return y_test_pred, train_accuracy, test_accuracy

def visualize_results(model, X_test, y_test, y_pred, train_acc, test_acc, digits):
    """Generate visualizations"""
    print("\nGenerating visualizations...")

    # Figure 1: Training metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(model.loss_curve_, linewidth=2, color='#2563eb')
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Training Loss', fontsize=12, fontweight='bold')
    ax1.set_title('Model Training Loss Over Epochs', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#f8f9fa')

    # Accuracy comparison
    accuracies = [train_acc*100, test_acc*100]
    labels = ['Training', 'Testing']
    colors = ['#10b981', '#3b82f6']
    bars = ax2.bar(labels, accuracies, color=colors, alpha=0.8, 
                   edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Training vs Testing Accuracy', fontsize=14, fontweight='bold')
    ax2.set_ylim([90, 101])
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.set_facecolor('#f8f9fa')

    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.2f}%', ha='center', va='bottom', 
                 fontweight='bold', fontsize=11)

    plt.tight_layout()
    plt.savefig('digit_recognition_metrics.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: digit_recognition_metrics.png")

    # Figure 2: Prediction samples
    fig, axes = plt.subplots(3, 6, figsize=(15, 8))
    fig.suptitle('Handwritten Digit Recognition - Predictions', 
                 fontsize=16, fontweight='bold', y=0.98)

    np.random.seed(42)
    sample_indices = np.random.choice(len(X_test), 18, replace=False)

    for idx, ax in enumerate(axes.flat):
        sample_idx = sample_indices[idx]
        image = X_test[sample_idx].reshape(8, 8)
        true_label = y_test[sample_idx]
        pred_label = y_pred[sample_idx]

        ax.imshow(image, cmap='gray_r')
        ax.axis('off')

        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f'True: {true_label}\nPred: {pred_label}', 
                     fontsize=10, fontweight='bold', color=color)

    plt.tight_layout()
    plt.savefig('digit_recognition_predictions.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: digit_recognition_predictions.png")

    plt.show()

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("HANDWRITTEN DIGIT RECOGNITION USING NEURAL NETWORK")
    print("="*70)

    # Step 1: Load data
    X, y, digits = load_and_prepare_data()

    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test = split_and_normalize_data(X, y)

    # Step 3: Build and train model
    model = build_and_train_model(X_train, y_train)

    # Step 4: Evaluate model
    y_pred, train_acc, test_acc = evaluate_model(
        model, X_train, X_test, y_train, y_test
    )

    # Step 5: Visualize results
    visualize_results(model, X_test, y_test, y_pred, 
                     train_acc, test_acc, digits)

    print("\n" + "="*70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main()
