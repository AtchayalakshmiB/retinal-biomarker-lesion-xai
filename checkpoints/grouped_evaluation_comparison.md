# Head-to-Head Model Performance Comparison
- **Evaluation Date**: 2026-07-30 17:35:12
- **Evaluation Test size**: 810 images

## Overall Performance (Macro Averages)
| Metric | Baseline Model (45 Classes) | New Grouped Model (6 Classes) | Improvement |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.7743 | 0.7074 | -0.0669 |
| **Precision** | 0.0881 | 0.4266 | +0.3385 |
| **F1-Score** | 0.0989 | 0.5822 | +0.4833 |
| **Sensitivity (Recall)** | 0.2371 | 0.9469 | +0.7098 |
| **Specificity** | 0.7819 | 0.6443 | -0.1376 |
| **AUROC** | 0.7102 | 0.9143 | +0.2041 |
| **AUPRC (Average Precision)** | 0.1643 | 0.7867 | +0.6224 |

## New Grouped Model Per-Class Metrics
| Class | Test Positives | Threshold | Accuracy | Precision | F1-Score | Sensitivity | Specificity | AUROC | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 186 | 0.40 | 0.7889 | 0.5212 | 0.6827 | 0.9892 | 0.7292 | 0.9779 | 0.9200 |
| **Vascular_Retinopathy** | 198 | 0.40 | 0.8074 | 0.5614 | 0.7111 | 0.9697 | 0.7549 | 0.9680 | 0.9251 |
| **Macular_Pathology** | 180 | 0.40 | 0.6580 | 0.3895 | 0.5525 | 0.9500 | 0.5746 | 0.9064 | 0.7886 |
| **Optic_Neuropathy** | 153 | 0.40 | 0.5790 | 0.2965 | 0.4455 | 0.8954 | 0.5053 | 0.8462 | 0.6797 |
| **Structural_Degeneration** | 126 | 0.40 | 0.8296 | 0.4754 | 0.6270 | 0.9206 | 0.8129 | 0.9411 | 0.8305 |
| **Other_Anomalies** | 160 | 0.40 | 0.5815 | 0.3155 | 0.4744 | 0.9563 | 0.4892 | 0.8460 | 0.5762 |