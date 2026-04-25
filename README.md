# Parking Spot Occupancy Detection

Ben Javier, Aidan Donnelly, Dan Gagnier - Spring 2026

Fine-tuned YOLOv8n on the PKLot dataset to detect and classify parking spots as empty or occupied. Trained for 10 epochs on Colab, achieving mAP50 of 0.993 and F1 of 0.979 at a confidence threshold of 0.56.

## Dataset

Download PKLot from [Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) and place the extracted folder as `dataset/` in the project root.

## Files

- `train.ipynb`: fine-tuning on Colab
- `eda.ipynb`: exploratory data analysis of PKLot
- `evaluations.ipynb`: evaluation plots, confusion matrix, baseline comparison
- `final_model.pt`: trained weights
- `loss_curves.png`: training/validation loss over 10 epochs

## Dependencies

- `ultralytics`: YOLOv8 training and inference
- `opencv-python`: image I/O and drawing
- `numpy`: array operations
