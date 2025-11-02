# Real-Time-Deepfake-Detection

## 📋 Project Description

This project focuses on building a real-time deepfake detection system using Deep Learning techniques. The system is capable of analyzing videos and images to determine whether the content is real or fake with high accuracy.

## 🎯 Objectives

- Develop Deep Learning models to detect deepfakes in videos and images
- Build a high-performance real-time detection system
- Compare the effectiveness of different model architectures (Shallow NN, CNN, ResNet50, EfficientNet)
- Optimize models for mobile deployment through TensorFlow Lite

## 📊 Dataset

The project uses the **FaceForensics Dataset** from Kaggle:

🔗 **Dataset Link**: [https://www.kaggle.com/datasets/hungle3401/faceforensics](https://www.kaggle.com/datasets/hungle3401/faceforensics)

The dataset includes:
- **Fake videos**: Videos processed using deepfake techniques
- **Real videos**: Original, unprocessed videos
- **Total**: 8,000 frames after balancing (4,000 fake + 4,000 real)

## 🏗️ Project Architecture

### Week 2: Dataset Preparation
- **Frame extraction from videos**: Using OpenCV to extract 20 evenly distributed frames from each video
- **Data organization**: Split dataset into train/test (80/20)
- **Data balancing**: Using oversampling to handle class imbalance
- **Data Augmentation**: 
  - Resize (224x224)
  - Random rotation (±15°)
  - Random horizontal flip
  - Normalization

### Week 3: Shallow Neural Network
- **Architecture**: 
  - Input layer: 150,528 features (224x224x3)
  - Hidden layer: 256 units with ReLU activation
  - Output layer: 1 unit with Sigmoid activation
- **Results**: Test Accuracy ~50.31% (baseline)

### Week 4: Convolutional Neural Network (CNN)
- **Architecture**:
  - Conv2D layers with 32, 64, 128 filters
  - MaxPooling2D after each conv layer
  - Dense layers: 512 units with Dropout 0.5
  - Binary classification output

### Week 5: Fine-tuning ResNet50
- **Base model**: ResNet50 pre-trained on ImageNet
- **Fine-tuning**: Unfreeze last 20 layers
- **Optimizations**:
  - GlobalAveragePooling2D instead of Flatten
  - Batch Normalization
  - L2 Regularization (0.001)
  - Dropout (0.5)
  - Dense layers: 1024 → 512 → 1
- **Callbacks**:
  - ReduceLROnPlateau
  - EarlyStopping
  - ModelCheckpoint
  - TensorBoard
- **Results**: Validation Accuracy ~76.31%

### Week 6: Hyperparameter Tuning
- **Tool**: Keras Tuner (RandomSearch)
- **Optimizations**:
  - Number of convolutional layers (1-3)
  - Number of filters per layer (32-256)
  - Kernel size (3x3 or 5x5)
  - Activation function (ReLU, tanh)
  - Learning rate (0.01, 0.001, 0.0001)
- **Results**: Test Accuracy ~86.80%

### Week 7: TensorFlow Lite & Real-time Deployment
- **Model conversion**: 
  - TensorFlow Lite with quantization to reduce model size
  - Inference time optimization
- **Flask Web Application**:
  - Real-time video streaming from webcam
  - Upload and analyze images
  - Display FPS and confidence score
  - Performance monitoring
- **Optimizations**:
  - Threading for frame capture
  - Batch processing
  - Efficient preprocessing with OpenCV

### Week 8: Model Evaluation & EfficientNet
- **Model evaluation**:
  - Confusion Matrix
  - Classification Report
  - ROC Curve and AUC Score
  - Precision-Recall Curve
- **EfficientNetB2 experimentation**:
  - Pre-trained EfficientNetB2 with Mixed Precision Training
  - Fine-tuning last 15 layers
  - L2 Regularization and Dropout
  - Comparison with ResNet50

## 🛠️ Technologies Used

### Deep Learning Frameworks
- **PyTorch**: For Shallow Neural Network
- **TensorFlow/Keras**: For CNN, ResNet50, EfficientNet
- **TensorFlow Lite**: For mobile deployment

### Data Processing Libraries
- **OpenCV (cv2)**: Video and frame processing
- **PIL/Pillow**: Image processing
- **NumPy**: Numerical computations
- **Pandas**: Metadata management

### Tools & Utilities
- **Keras Tuner**: Hyperparameter tuning
- **Flask**: Web application framework
- **ngrok**: Public URL tunneling for testing
- **scikit-learn**: Metrics and utilities

### Data Augmentation
- **ImageDataGenerator**: Data augmentation during training

## 📁 Project Structure

```
DPL_Project-main/
├── README.md                           # This file
├── note.ipynb                          # Notebook for Week 2-3
├── src.ipynb                           # Main notebook for entire project
├── FinalProject_DPL.pdf                # Project documentation
├── Real_Time_Deepfake_Detection_DPL_Sample_Project (1).pdf
└── ReportGr3.pdf                       # Group report
```

## 🚀 Installation Guide

### System Requirements
- Python 3.8+
- GPU (recommended) or CPU
- RAM: Minimum 8GB (recommended 16GB+)
- Storage: Sufficient space for dataset (~2GB+)

### Installing Dependencies

```bash
# Install basic libraries
pip install numpy pandas opencv-python pillow matplotlib seaborn

# PyTorch (for Shallow NN)
pip install torch torchvision

# TensorFlow/Keras
pip install tensorflow

# Flask and utilities
pip install flask pyngrok

# Keras Tuner
pip install keras-tuner

# scikit-learn
pip install scikit-learn
```

### Downloading Dataset

1. Visit [Kaggle Dataset](https://www.kaggle.com/datasets/hungle3401/faceforensics)
2. Download the dataset and extract it to the `data/` folder
3. Folder structure:
   ```
   data/
   ├── fake/
   │   ├── video1.mp4
   │   ├── video2.mp4
   │   └── ...
   └── real/
       ├── video1.mp4
       ├── video2.mp4
       └── ...
   ```

## 💻 Usage

### 1. Dataset Preparation

Run notebook `note.ipynb` or `src.ipynb` from Week 2 to:
- Extract frames from videos
- Organize and balance the dataset
- Create metadata CSV files

```python
# Example usage
src_folder = 'data'
dest_folder = 'organized_data'
categories = ['fake', 'real']

metadata_df = split_data(src_folder, dest_folder, categories)
metadata_df.to_csv('metadata.csv', index=False)
```

### 2. Model Training

#### ResNet50 Fine-tuning:
```python
# See details in src.ipynb - Week 5
# Model will be saved as: resnet50_finetuned.keras
```

#### EfficientNet:
```python
# See details in src.ipynb - Week 8
# Model will be saved as: efficientnet_optimized.keras
```

### 3. Convert to TensorFlow Lite

```python
import tensorflow as tf

model = tf.keras.models.load_model("resnet50_finetuned.keras")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("resnet50_finetuned.tflite", "wb") as f:
    f.write(tflite_model)
```

### 4. Run Flask Application (Real-time)

```python
# See details in src.ipynb - Week 7
# Or run the Flask app Python file directly

python app.py
```

Then access:
- Local: `http://localhost:5000`
- Public URL (if using ngrok): Displayed in console

## 📈 Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Shallow NN | 50.31% | - | - | - |
| CNN | ~60% | - | - | - |
| ResNet50 (Fine-tuned) | 76.31% | 0.49 | 0.49 | 0.49 |
| EfficientNetB2 | Training | - | - | - |
| Tuned CNN | 86.80% | - | - | - |

### Real-time Performance
- **FPS**: ~15-30 FPS (depending on hardware)
- **Latency**: ~30-65ms per frame
- **Model Size**: 
  - ResNet50: ~100MB (Keras)
  - ResNet50: ~25MB (TensorFlow Lite quantized)

## 🔬 Analysis and Evaluation

### Confusion Matrix
- **True Positives (TP)**: Correctly detected fake
- **True Negatives (TN)**: Correctly detected real
- **False Positives (FP)**: Misclassified real as fake
- **False Negatives (FN)**: Misclassified fake as real

### ROC Curve
- **AUC Score**: Overall classification capability assessment

### Challenges and Solutions
1. **Class Imbalance**: 
   - ✅ Used oversampling to balance the dataset
   
2. **Overfitting**: 
   - ✅ Dropout layers
   - ✅ L2 Regularization
   - ✅ Early Stopping
   - ✅ Data Augmentation

3. **Real-time Performance**: 
   - ✅ TensorFlow Lite quantization
   - ✅ Threading for frame capture
   - ✅ Batch processing

## 📚 References

- FaceForensics Dataset: [Paper](https://arxiv.org/abs/1903.09172)
- ResNet50: [Deep Residual Learning](https://arxiv.org/abs/1512.03385)
- EfficientNet: [Rethinking Model Scaling](https://arxiv.org/abs/1905.11946)
- TensorFlow Lite: [Official Documentation](https://www.tensorflow.org/lite)

## 👥 Author

- **Nguyen Vu Huy** - CE180384

## 📄 License

This project is developed for educational and research purposes.

## 🙏 Acknowledgments

- FaceForensics Dataset creators
- TensorFlow and PyTorch communities
- All open-source libraries used

## 📝 Notes

- Dataset is split train/test with 80/20 ratio
- All models are saved in `.keras` or `.tflite` format
- Metadata is saved as CSV files (`metadata.csv`, `balanced_metadata.csv`)
- Notebooks were run on Google Colab with GPU

---

**Note**: This is a research project. Results may vary depending on the dataset and hardware used.
