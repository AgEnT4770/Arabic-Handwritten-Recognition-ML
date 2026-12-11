# Arabic Handwritten Letter Recognition on Hijja2

A Deep Learning course project that re-implements the CNN architecture described by **Najadat et al. (2019)** and evaluates it on the **Hijja2** Arabic handwritten-letter dataset. The project also trains a capacity-matched fully connected neural network (MLP) baseline to examine the effect of convolutional layers.

## Project contents

- `Hijja2_Najadat_CNN_vs_MLP_final_v2.ipynb` — the main project notebook. It contains the complete workflow, explanations, training, plots, and evaluation.
- `najadat2019.pdf` — the research paper used as the CNN reference.
- `Hijja2_Najadat_CNN_Project_Report (1).docx` — the project report draft.
- `DL Project Guidlines.pdf` — the course project guidelines (original filename).
- `TEAM_CONTRIBUTION_PLAN.md` — team members' responsibilities and collaboration plan.

## Dataset

The notebook downloads Hijja2 from its public GitHub repository:

<https://github.com/israksu/Hijja2>

The notebook describes the dataset as **47,434 raw PNG images across 29 Arabic-letter classes**. Images are preprocessed to 32 × 32 grayscale inputs. The project uses a stratified train/validation/test split.

**Dataset note:** The reference paper reports results on AHCD (28 classes), whereas this project evaluates on Hijja2 (29 classes). Therefore, the paper's accuracy is a reference only, not a directly comparable benchmark.

## How to run

The simplest way to run the project is with **Google Colab**:

1. Upload `Hijja2_Najadat_CNN_vs_MLP_final_v2.ipynb` to Google Colab, or open it from the GitHub repository.
2. Select a runtime (GPU is optional; the notebook also supports CPU execution).
3. Run the notebook cells from top to bottom.
4. The notebook's dataset-download cell clones Hijja2 into the Colab runtime. An internet connection is required for this step.
5. The notebook installs TensorFlow in its setup cell. Other imported libraries include NumPy, pandas, Matplotlib, Seaborn, Pillow, scikit-learn, and IPython; Colab commonly provides these already.

The notebook uses a fixed random seed (`42`) for reproducibility. Training and evaluation can take time, especially on CPU.

## Notebook workflow

1. Download the Hijja2 dataset.
2. Import libraries and set reproducibility options.
3. Preprocess images and set up the 29 class labels.
4. Load images and inspect the data and class distribution.
5. Create stratified training, validation, and test splits.
6. Train an MLP baseline.
7. Implement and train the Najadat et al. (2019) CNN.
8. Plot training and validation curves.
9. Evaluate both models using test accuracy, macro-F1, loss, per-class metrics, confusion matrices, and error analysis.
10. Discuss findings and limitations.

## Models

- **MLP baseline:** flattens each 32 × 32 image and uses fully connected layers.
- **CNN:** re-implements the paper's convolutional design, documenting implementation choices where the paper does not specify every detail.

The notebook aims to keep the comparison fair by using similar model capacity and shared training settings where documented in the notebook.
