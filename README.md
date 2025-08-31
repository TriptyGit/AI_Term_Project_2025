
---

# TOM24 Crop Disease & Pest Classification with XAI

A Streamlit web application that demonstrates Explainable AI (XAI) techniques for crop disease and pest classification using the TOM24 dataset.

## 📋 Project Overview

This application allows users to:

* Select from **six trained models**:

  * CustomCNN (LeafNetCNN)
  * ResNet18
  * EfficientNet-B0
  * DenseNet121
  * SqueezeNet1.1
  * DeiT-S (Vision Transformer, Linear Probe)
* Upload images or use sample images for prediction
* View top-3 predictions with confidence scores
* Compare five different XAI explanation methods:

  * Grad-CAM
  * Grad-CAM++
  * Eigen-CAM
  * Ablation-CAM
  * LIME
* Download visualization results

## 🏗️ Project Structure

```
project_folder/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
│
├── models/               # Model weights directory
│   ├── custom_cnn_best.pth
│   ├── resnet18_best.pth
│   ├── efficientnet_best.pth
│   ├── densenet121_best.pth
│   ├── squeezenet_best.pth
│   └── deit_s_linear_probe_best.pth
│
```

## 🚀 Setup Instructions

### 1. Clone/Download the Repository

```bash
git clone [your-repository-url]
cd [project-folder]
```

### 2. Create Virtual Environment (Recommended)

```bash
conda create -n xai_app python=3.8
conda activate xai_app
```

or

```bash
python -m venv xai_app
source xai_app/bin/activate  # On Windows: xai_app\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Place Model Weights

Create a `models/` folder in your project directory and place your trained model files:

* `custom_cnn_best.pth` (LeafNetCNN model)
* `resnet18_best.pth` (ResNet18 model)
* `efficientnet_best.pth` (EfficientNet-B0 model)
* `densenet121_best.pth` (DenseNet121 model)
* `squeezenet_best.pth` (SqueezeNet1.1 model)
* `deit_s_linear_probe_best.pth` (DeiT-S model, Linear Probe)

**Important:** File names must match exactly.

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open in your web browser at `http://localhost:8501`

## 📊 Dataset Information

**TOM24 Dataset Classes:**

1. `maize_diseases`
2. `maize_pests`
3. `maize_pests_activities`
4. `onion_diseases`
5. `onion_pests`
6. `tomato_diseases`
7. `tomato_pests`

## 🤖 Model Information

### 1. CustomCNN (LeafNetCNN)

* **Architecture:** Custom CNN with mixed kernel sizes
* **Features:** Asymmetric kernels (3x5, 1x3, 3x1), batch normalization, dropout
* **Input Size:** 224x224x3
* **Parameters:** \~500K

### 2. ResNet18

* **Architecture:** Residual connections with 18 layers
* **Features:** Skip connections, stable training
* **Parameters:** \~11.7M

### 3. EfficientNet-B0

* **Architecture:** Compound scaling CNN
* **Features:** Mobile-optimized, depth-wise convolutions
* **Parameters:** \~5.3M

### 4. DenseNet121

* **Architecture:** Dense connections across layers
* **Features:** Feature reuse, efficient parameter usage
* **Parameters:** \~8M

### 5. SqueezeNet1.1

* **Architecture:** Lightweight CNN with Fire modules
* **Features:** Extremely small parameter size (\~1.2M)

### 6. DeiT-S (Vision Transformer, Linear Probe)

* **Architecture:** Transformer-based image classification
* **Features:** Uses self-attention for long-range dependencies
* **Parameters:** \~22M
## 📑 Model Summary

| Model Name             | Architecture / Notes                   | Input Size | Parameters | Best Checkpoint File             |
| ---------------------- | -------------------------------------- | ---------- | ---------- | -------------------------------- |
| CustomCNN (LeafNetCNN) | Custom CNN with mixed kernel sizes     | 224x224x3  | ~500K      | custom_cnn_best.pth              |
| ResNet18               | Residual connections, 18 layers        | 224x224x3  | ~11.7M     | resnet18_best.pth                |
| EfficientNet-B0        | Compound scaling CNN, mobile-optimized | 224x224x3  | ~5.3M      | efficientnet_best.pth            |
| DenseNet121            | Dense connections, feature reuse       | 224x224x3  | ~8M        | densenet121_best.pth             |
| SqueezeNet1.1          | Lightweight CNN with Fire modules      | 224x224x3  | ~1.2M      | squeezenet_best.pth              |
| DeiT-S (Linear Probe)  | Vision Transformer                     | 224x224x3  | ~22M       | deit_s_linear_probe_best.pth     |

## 🔍 XAI Methods Explained

### Gradient-based Methods
- **Grad-CAM:** Uses gradients to highlight important regions  
- **Grad-CAM++:** Improved version with better localization  
- **Eigen-CAM:** Uses principal components of feature maps  

### Perturbation-based Methods
- **Ablation-CAM:** Removes parts of input to see impact  
- **LIME:** Local surrogate model explanations  

---

## 🎯 Usage Guide

1. **Select Model:** Choose from the dropdown in the sidebar  
2. **Upload Image:** Use the file uploader or select a sample image  
3. **View Predictions:** See top-3 predictions with confidence scores  
4. **Analyze Explanations:** Compare the five XAI visualizations  
5. **Download Results:** Save the explanation grid as PNG  

---

## 🔧 Troubleshooting

### Common Issues

**Model Loading Errors:**  
- Ensure model files are in the correct `models/` folder  
- Check that file names match exactly  
- Verify model files are not corrupted  

**Memory Issues:**  
- Reduce batch size in code if needed  
- Close other applications to free RAM  
- Use CPU instead of GPU for testing  

**Import Errors:**  
- Ensure all dependencies are installed: `pip install -r requirements.txt`  
- Check Python version compatibility (3.7+ recommended)  

### Performance Tips
- Use GPU if available for faster processing  
- Resize large images before upload  
- Close browser tabs to free memory  


## 👥 Team Members

* Tahura Akter Tripty (ID:2022-1-60-051)
* Md Sabbir Hossain  (ID:2022-3-60-024)
* Fayroz Tasnim Rowza (ID:2022-3-60-011)
* Mithila Mostofa Tonni (ID:2023-1-60-155)
## 🔒 Academic Integrity

This project represents original work by our team. External resources used:

- **PyTorch** framework for deep learning  
- **Streamlit** for web application  
- **pytorch-grad-cam** library for CAM methods  
- **LIME** library for local explanations  
- **TOM24 dataset** (properly cited in research)  

---

## 📚 Dependencies

Core libraries:

- **streamlit** – Web application framework  
- **torch & torchvision** – Deep learning framework  
- **opencv-python** – Image processing  
- **matplotlib** – Visualization  
- **numpy** – Numerical computing  
- **Pillow** – Image handling  
- **lime** – Local explanations  
- **pytorch-grad-cam** – Gradient-based explanations  
## 📞 Support

For issues or questions:

- Check the **Troubleshooting** section above  
- Verify all **setup steps** are completed  
- Ensure **model weights** are correctly placed  
- Contact **team members** for assistance  

---

