# Data-Science-Fundamentals Mid Term Project
Repository for the course: Data Science Fundamentals, University of Bern

**Background Questions:**

*Which packages are available for ML? Describe the pros and cons and document the availability.*

| Package | Primary use case | Pros | Cons | 
| :--- | :--- | :--- | :--- |
| PyTorch | Research, LLMs, & <br> Modern Production | Intuitive: "Pythonic" design. <br> Dynamic: Excellent for debugging. <br> Hegemony: Most 2026 research papers use it. | Slightly less efficient <br> for very old legacy mobile/edge <br> hardware compared to TFLite. |
| TensorFlow | Enterprise & <br> Mobile Deployment | Production Ready: Best-in-class MLOps (TFX) <br> Edge: Dominates mobile/IoT via TFLite. | Steeper learning curve; rigid "graph" <br> logic can be harder to debug than PyTorch. |
| Keras 3 | Multi-Backend <br> Modeling | Flexibility: One code base runs <br> on PyTorch, JAX, or TensorFlow. <br> Simplicity: High-level API | Can lack the granular, "low-level" <br> control  required for bleeding-edge <br> architectural research |
| JAX | High-Performance <br> Computing | Speed: Optimized for TPUs  and massive scale. <br> Functional: Great for complex math/physics ML. | Not a "framework" but a library; <br> requires a shift in mindset <br> to functional programming. |

*What is Chembl? How do you access it?*

ChEMBL is a manually curated database of bioactive molecules with drug-like properties. It brings together chemical, bioactivity and genomic data to aid the translation of genomic information into effective new drugs. Acces to ChEMBL and all its data via www.ebi.ca.uk/chembl

*What is machine learning, and how does it differ from traditional programming?*

Machine learning can be described as a subfield of AI that focuses on building systems that learn from data rather then following pre-set instructions. The main differences between machine learning and traditional programming are: <br> Traditional programming: Human creates the rules by turnig logic into code. <br> Machine learning: Human provides the data and the computer dicovers the logic themselfes.

*What are the key concepts and techniques in machine learning?*

Foundational learning paradigms: Supervised learning, unsupervised learning, reinforcement learning <br> Core Techniques & Architectures: Neural Networks & Deep Learning, Ensemble Methods <br> Modern Techniques: Fine-Tuning, Retrieval augmented generation (RAG), Quantization <br> Key Mathematical Concepts: Linear algebra, Probability & statistics, Optimisation <br> Machine learning operations (MLOps): Data cleaning, Feature engineering, Model monitoring

*What are the different types of machine learning algorithms?*

| Type | Goal | Data Type| Real-World Example |
| :--- | :--- | :--- | :--- |
| Supervised | Predict specific labels/values | Labeled (Answers provided) | Credit scoring, Face detection | 
| Unsupervised | Find hidden patterns | Unlabeled (No answers) | Customer segmentation, Fraud detection | 
| Reinforcement | Learn a sequence of actions | Trial and Error | Robotics, Autonomous driving| 
| Deep Learning | Solve high-complexity tasks | Raw pixels, Audio, Text | ChatGPT, Real-time translation |

*What are the common applications of machine learning?*

Modern day applications of machine learning: <br> - Healthcare (Medical imaging, diagnostics, drug discovery) <br> - Finances (e. g. Fraud detection) <br> - E-commerce <br> - In daily life (Real life translations, virtual assistants) <br> - Security (e. g. cyber space)

*How do you evaluate the performance of a machine learning model?*

Evaluating classification (categories): <br> - Accuracy <br> - Precision <br> - Recall <br> - F1 score <br> - AUC-ROC <br> Evaluating Regression (numbers): <br> - Mean absolute error <br> - Mean squared error <br> - R-squared <br> Evaluating generative AI (LLMs & agents): <br> - Groundedness <br> - BLEU/ROUGE <br> - Task completion rate <br> MLOps: <br> - Data Drift <br> - Latency <br> - Fairness/Bias

*How do you prepare data for use in a machine learning model?*

Correct and clean your data, preform distribution checks (some kind of visualisation), transform your data according to the kind of algorithm you want to use, do data splitting and address any data imbalances.

*What are some common challenges in machine learning, and how can they be addressed?*

| Challenge |	Quick Fix	| Long-term Strategy |
| :--- | :--- | :--- |
| Messy Data	| Outlier removal |	Automated data validation pipelines |
| Model Drift |	Manual retrain | MLOps monitoring with auto-retraining |
| Bias | Re-weighting data | Diverse data collection & bias audits |
| High Costs | Quantization | Efficient architecture selection (e.g., LoRA) |
| Complexity | Documentation | MLOps (Model Registries & Versioning) |

*What are some resources and tools available to help you learn and practice machine learning?*

For the fundamentals: DeepLearning.AI (Coursera) Machine Learning Specialization <br> For coders: Fast.ai - Practical Deep Learning <br> For Advanced Theory: MIT OpenCourseWare (6.036) <br> For 2026 Trends: Google AI Essentials <br> Some platforms for practice: Kaggle, Hugging Face or Dataquest / DataCamp <br> Some developement tools: VS Code + GitHub Copilot, Google Colab or PyTorch

---

**Questions to the tutorial**

*What is in the training set, how big is it?*

We've got a ChEMBL data set of experimentally measured drug like molecules. The file contains 6 columns (smiles, standard value, standard units, target_chembl_id and molecule_chembl_id + unnamed index column) and exactly 179,872 rows (molecule measurements).

*What modifications do you need to do to the data set to perform the tutorial.*

To succesfully perform the tutorial, some structural modifications are necessary. The unnamed index column must be dropped as it is not of use for our tutorial. Most importantly, because the original kinase.csv data set contains multiple kinase targets we must pick one in order to be able to run this code (pick the most common target) and we have to convert the  activity to the target format used by the model (pIC50). Finally, we have to add SMILES validation before fingerprinting.

*What is a test set? Any other types of set?*

Test set: A portion of the data kept completely separate from training, used only at the end to evaluate how well the model generalizes to unseen data. <br> Other common sets:

- Training set → used to fit the model (learn patterns)
- Validation set → used to tune hyperparameters and monitor overfitting
- Test set → used once for final evaluation

*Before starting describe with 1-2 sentences, in your own words, what is done in each of the cells?*

"1) Imports all the notebooks necessary. 2) Defines the notebooks directory and a subfolder so that later cells can read files relative to the notebook location. 3) Loads the csv data file and resets the index. 4) Prints the dataframe shape and `df.info()` so you can see row count, column names, dtypes, and missingness. 5) Runs `df.head()` to show example rows which is just a safety check to make sure that the data loaded correctly and contains the columns expected by later cells. 6) This keeps only the necessary columns used for further evaluation. 7) Defines a helper function that turns a `SMILES` string into a fingerprint vector using `RDKit`. 8) Applies `smiles_to_fp` to every `canonical_smiles` entry and stores the result in a new `fingerprints_df` column, then prints the resulting shape and previews the first rows. 9) Uses `train_test_split` to split fingerprints and pIC50 into training and test sets with a 70/30 split and `random_state=42`. 10) Defines the neural network architecture. 11) Sets the training hyperparameters. 12) Trains the models for different batch sizes. 13) Plots the training/validation losses. 14) Evaluates the trained model on the test set. 15) Generates predictions on the test set. 16) Creates scatter plot of predicted vs true test pIC50. 17) Loads external unlabeled compounds. 18) Fingerprints the external set. 19) Predicts pIC50 for the external compounds. 20) Ranks and show the top 3 predicted actives.

---

**Performing the tutorial T022**

Running the kinase.csv file into the ML of T022 on my local devise went as followed:

*First, all the necessary libraries were imported an pathways defined.*

```python
from pathlib import Path
from warnings import filterwarnings

filterwarnings("ignore")

# Neural network specific libraries
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import ModelCheckpoint

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Draw, rdFingerprintGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


# =========================
# Paths
# =========================
HERE = Path(__file__).parent.resolve()
DATA = HERE / "data"

TRAIN_FILE = DATA / "kinase.csv"
EXTERNAL_FILE = DATA / "test.csv"
BEST_WEIGHTS_FILE = DATA / "best_weights.weights.h5"
PREDICTIONS_FILE = DATA / "predicted_pIC50_df.csv"
```

*Next we defined all the functions which were later used to train our model.*

```python
# =========================
# Helper functions
# =========================
def smiles_to_fp(smiles, method="maccs", n_bits=2048):
    """
    Convert a SMILES string to a fingerprint array.

    Parameters
    ----------
    smiles : str
        Molecule as SMILES.
    method : str
        Fingerprint type: 'maccs', 'morgan2', or 'morgan3'.
    n_bits : int
        Fingerprint size for Morgan fingerprints.

    Returns
    -------
    np.ndarray or None
        Fingerprint array, or None if SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if method == "maccs":
        return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=float)

    if method == "morgan2":
        fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        return np.array(fpg.GetCountFingerprint(mol), dtype=float)

    if method == "morgan3":
        fpg = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=n_bits)
        return np.array(fpg.GetCountFingerprint(mol), dtype=float)

    print(f"Warning: Wrong method specified: {method}. Defaulting to MACCS.")
    return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=float)


def neural_network_model(hidden1, hidden2, input_dim):
    """
    Build the T022-style regression neural network.
    """
    model = Sequential()
    model.add(Dense(hidden1, activation="relu", name="layer1", input_shape=(input_dim,)))
    model.add(Dense(hidden2, activation="relu", name="layer2"))
    model.add(Dense(1, activation="linear", name="layer3"))
    model.compile(loss="mean_squared_error", optimizer="adam", metrics=["mse", "mae"])
    return model


def find_smiles_column(df):
    """
    Find the SMILES column in an external dataset.
    """
    candidates = ["canonical_smiles", "smiles", "SMILES"]
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"No SMILES column found. Expected one of: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )
```

*Now, we can load our csv file. Simultaneously, we have to modify our data so we can use it for our model.* 

```python
# =========================
# Load and clean training data
# =========================
df = pd.read_csv(TRAIN_FILE, index_col=0).reset_index(drop=True)

# Keep only valid nM activity values
df = df[df["standard_units"] == "nM"].copy()
df = df[df["standard_value"].notna()].copy()
df = df[df["standard_value"] > 0].copy()

# Keep only one target (most common target)
target_id = df["target_chembl_id"].value_counts().idxmax()
df = df[df["target_chembl_id"] == target_id].copy()
print("Using target:", target_id)

# Convert activity to pIC50
df["pIC50"] = -np.log10(df["standard_value"] * 1e-9)

# Keep needed columns
chembl_df = df[["smiles", "pIC50"]].copy()

print("Shape of cleaned dataframe:", chembl_df.shape)
print(chembl_df.head())
```
Output
```text
Using target: CHEMBL2971
Shape of cleaned dataframe: (5429, 2)
                                                smiles     pIC50
614  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.327902
615  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.698970
616  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.638272
617  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.698970
618  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  9.508638
```

*Next step: Convert the training SMILES to fingerprints*

```python
# Convert training SMILES to fingerprints
chembl_df["fingerprints_df"] = chembl_df["smiles"].apply(smiles_to_fp)
chembl_df = chembl_df[chembl_df["fingerprints_df"].notna()].copy()

print("Shape after fingerprinting:", chembl_df.shape)
print(chembl_df.head(3))

if chembl_df.empty:
    raise ValueError("No valid molecules remained after fingerprint generation.")
```
Output
```text
Shape after fingerprinting: (5429, 3)
                                                smiles  ...                                    fingerprints_df
614  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
615  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
616  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
```

*To built an train our X and Y split, we used the following prompt:*

```python
# Build X and y
X = np.array(list(chembl_df["fingerprints_df"]), dtype=float)
y = chembl_df[["pIC50"]].values.astype(float)

print("X shape:", X.shape)
print("y shape:", y.shape)

input_dim = X.shape[1]


# =========================
# Train/test split
# =========================
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Shape of training data:", x_train.shape)
print("Shape of test data:", x_test.shape)
```
Output
```text
[3 rows x 3 columns]
X shape: (5429, 167)
y shape: (5429, 1)
Shape of training data: (3800, 167)
Shape of test data: (1629, 167)
```

*Now, we can start shaping our neural network and test it by comparing different batch sizes.*

```python
# =========================
# Neural network parameters
# =========================
batch_sizes = [16, 32, 64]
nb_epoch = 50
layer1_size = 64
layer2_size = 32


# =========================
# Compare batch sizes
# =========================
fig = plt.figure(figsize=(12, 6))
sns.set(color_codes=True)

for index, batch in enumerate(batch_sizes):
    fig.add_subplot(1, len(batch_sizes), index + 1)
    model = neural_network_model(layer1_size, layer2_size, input_dim)

    history = model.fit(
        x_train,
        y_train,
        batch_size=batch,
        validation_data=(x_test, y_test),
        verbose=0,
        epochs=nb_epoch,
    )

    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="test")
    plt.legend(["train", "test"], loc="upper right")
    plt.ylabel("loss")
    plt.xlabel("epoch")
    plt.title(
        f"test loss = {history.history['val_loss'][nb_epoch - 1]:.2f}, "
        f"batch size = {batch}"
    )

plt.tight_layout()
plt.show()
```

Giving us these three plots:

<img width="1200" height="600" alt="Image" src="https://github.com/user-attachments/assets/3f2f6889-2b69-45d1-bbf5-983e5041b1eb" />

*Now the final training with the checkpoint and evaluating the test set.*

```python
# =========================
# Final training with checkpoint
# =========================
checkpoint = ModelCheckpoint(
    str(BEST_WEIGHTS_FILE),
    monitor="loss",
    verbose=0,
    save_best_only=True,
    mode="min",
    save_weights_only=True,
)
callbacks_list = [checkpoint]

model = neural_network_model(layer1_size, layer2_size, input_dim)

model.fit(
    x_train,
    y_train,
    epochs=nb_epoch,
    batch_size=16,
    callbacks=callbacks_list,
    verbose=0,
)

# Load best saved weights before evaluation
model.load_weights(BEST_WEIGHTS_FILE)


# =========================
# Evaluate on test set
# =========================
print("Evaluate the model on the test data")
scores = model.evaluate(x_test, y_test, verbose=0)
print(f" loss: {scores[0]:.2f}")
print(f" mse (same as loss): {scores[1]:.2f}")
print(f" mae: {scores[2]:.2f}")
```
Output
```text
Evaluate the model on the test data
 loss: 0.86
 mse (same as loss): 0.86
 mae: 0.71
```

*Predicting the first five pIC50 values:*

```python
# =========================
# Predict on test set
# =========================
y_pred = model.predict(x_test, verbose=0)

print("First 5 predicted pIC50 values:")
for value in y_pred[:5]:
    print(f"{value[0]:.2f}")
```
Output:
```text
First 5 predicted pIC50 values:
7.50
6.46
7.83
7.77
8.50
```

*By creating a scatter plot, we get an estimate of how good our ML predictions.*

```python
# =========================
# Scatter plot
# =========================
limits = (0, 15)
fig, ax = plt.subplots()
ax.scatter(y_pred.flatten(), y_test.flatten(), marker=".")
lin = np.linspace(*limits, 100)
ax.plot(lin, lin)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Predicted values")
ax.set_ylabel("True values")
ax.set_title("Scatter plot: pIC50 values")
ax.set_xlim(limits)
ax.set_ylim(limits)
plt.show()
```
Output
<img width="640" height="480" alt="Image" src="https://github.com/user-attachments/assets/8a87ff6e-cd2d-4593-8dc8-1af0f8c4ef30" />

*Now using our trained neural network to predict external/unlabeled data.*

```python
# =========================
# Load external / unlabeled dataset
# =========================
external_data = pd.read_csv(EXTERNAL_FILE, index_col=0).reset_index(drop=True)
print("External data shape before fingerprinting:", external_data.shape)
print(external_data.head())

smiles_col = find_smiles_column(external_data)

# Convert external SMILES to fingerprints
external_data["fingerprints_df"] = external_data[smiles_col].apply(smiles_to_fp)
external_data = external_data[external_data["fingerprints_df"].notna()].copy()

print("External data shape after fingerprinting:", external_data.shape)
print(external_data.head(3))

if external_data.empty:
    raise ValueError("No valid molecules remained in external_data after fingerprinting.")

X_external = np.array(list(external_data["fingerprints_df"]), dtype=float)


# =========================
# Predict on external dataset
# =========================
predictions = model.predict(X_external, verbose=0)

predicted_pIC50 = pd.DataFrame(predictions, columns=["predicted_pIC50"])
predicted_pIC50_df = external_data.join(predicted_pIC50)

print(predicted_pIC50_df.head(3))

# Save predictions
predicted_pIC50_df.to_csv(PREDICTIONS_FILE)
```
Output
```text
External data shape before fingerprinting: (3, 1)
                                              SMILES
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...
External data shape after fingerprinting: (3, 2)
                                              SMILES                                    fingerprints_df
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
                                              SMILES  ... predicted_pIC50
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  ...        4.796732
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  ...        2.038124
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  ...        5.559792
```

*Finally, we can predict our top 3 chemical compounds.*

```python
# =========================
# Top 3 predicted compounds
# =========================
top3_drug = predicted_pIC50_df.nlargest(3, "predicted_pIC50")
print("Top 3 predicted compounds:")
print(top3_drug)

highest_pIC50 = top3_drug[smiles_col]
mols = [Chem.MolFromSmiles(smile) for smile in highest_pIC50]
pIC50_vals = top3_drug["predicted_pIC50"].tolist()
legends = [f"pIC50 value: {value:.2f}" for value in pIC50_vals]

img = Draw.MolsToGridImage(
    mols,
    molsPerRow=3,
    subImgSize=(450, 300),
    legends=legends,
)

# In a notebook this displays automatically; in script mode this may not.
# Save an image copy so the result is not lost.
img.save(DATA / "top3_predicted_molecules.png")
print("Saved molecule grid image to:", DATA / "top3_predicted_molecules.png")
```
Output:
```text
[3 rows x 3 columns]
Top 3 predicted compounds:
                                              SMILES  ... predicted_pIC50
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  ...        5.559792
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  ...        4.796732
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  ...        2.038124

[3 rows x 3 columns]
Saved molecule grid image to: C:\Users\lucas\OneDrive\Dokumente\Studium\Data Science Fundamentals\data\top3_predicted_molecules.png
```
<img width="1350" height="300" alt="Image" src="https://github.com/user-attachments/assets/f23a2201-c383-4317-8e89-4722d90cef32" />

---

**UBELIX**

*What is Ubelix?*

UBELIX is the high-performance computing (HPC) cluster of the University of Bern. It’s a supercomputer used to run large or computationally intensive tasks.

*How do you gain access?*

You gain access by:
- having a UniBE account
- being part of a course, research group, or project that is allowed to use UBELIX
- connecting via SSH (often through VPN if off-campus)

*How do you submit a job?*

You submit jobs using the Slurm scheduler. <br> Steps:
- Write a job script (job.sh)
- Submit it with: `sbatch job.sh` (The job then runs in the background on the cluster.)

*Who can have access?*

Access is available to:
- UniBE students
- researchers
- staff of the University of Bern

*What resources are available there?*

UBELIX provides:
- CPUs (many cores for parallel computing)
- large memory (RAM)
- GPUs (for deep learning, if requested)
- storage space
- software modules (Python, Anaconda, etc.)

**Running the code on UBELIX**

The trainig step was executed on the UBELIX cluster using a Random Forest model. The model was trained on the prepared kinase.csv dataset after fingerprint generation and train/test splitting. This demonstrates that the training process can be successfully performed on the HPC infrastructure.

In order to make this work, we had to slightly modifiy our code since models like TensorFlow are not included on the UBELIX cluster. <br> We adapted the T022 workflow to a different kinase target (CHEMBL2971) using ChEMBL data. Instead of the original neural network, we implemented a Random Forest model. Therefore, the Neural Network and library could be deleated and modifications on its training block (training, test and predictions) had to be done.
```python
from pathlib import Path
from warnings import filterwarnings

filterwarnings("ignore")

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Draw, rdFingerprintGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================
# Paths
# =========================
HERE = Path(__file__).parent.resolve()
DATA = HERE / "data"

TRAIN_FILE = DATA / "kinase.csv"
EXTERNAL_FILE = DATA / "test.csv"
BEST_WEIGHTS_FILE = DATA / "best_weights.weights.h5"
PREDICTIONS_FILE = DATA / "predicted_pIC50_df.csv"


# =========================
# Helper functions
# =========================
def smiles_to_fp(smiles, method="maccs", n_bits=2048):
    """
    Convert a SMILES string to a fingerprint array.

    Parameters
    ----------
    smiles : str
        Molecule as SMILES.
    method : str
        Fingerprint type: 'maccs', 'morgan2', or 'morgan3'.
    n_bits : int
        Fingerprint size for Morgan fingerprints.

    Returns
    -------
    np.ndarray or None
        Fingerprint array, or None if SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if method == "maccs":
        return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=float)

    if method == "morgan2":
        fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        return np.array(fpg.GetCountFingerprint(mol), dtype=float)

    if method == "morgan3":
        fpg = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=n_bits)
        return np.array(fpg.GetCountFingerprint(mol), dtype=float)

    print(f"Warning: Wrong method specified: {method}. Defaulting to MACCS.")
    return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=float)


def find_smiles_column(df):
    """
    Find the SMILES column in an external dataset.
    """
    candidates = ["canonical_smiles", "smiles", "SMILES"]
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"No SMILES column found. Expected one of: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


# =========================
# Load and clean training data
# =========================
df = pd.read_csv(TRAIN_FILE, index_col=0).reset_index(drop=True)

# Keep only valid nM activity values
df = df[df["standard_units"] == "nM"].copy()
df = df[df["standard_value"].notna()].copy()
df = df[df["standard_value"] > 0].copy()

# Keep only one target (most common target)
target_id = df["target_chembl_id"].value_counts().idxmax()
df = df[df["target_chembl_id"] == target_id].copy()
print("Using target:", target_id)

# Convert activity to pIC50
df["pIC50"] = -np.log10(df["standard_value"] * 1e-9)

# Keep needed columns
chembl_df = df[["smiles", "pIC50"]].copy()

print("Shape of cleaned dataframe:", chembl_df.shape)
print(chembl_df.head())

# Convert training SMILES to fingerprints
chembl_df["fingerprints_df"] = chembl_df["smiles"].apply(smiles_to_fp)
chembl_df = chembl_df[chembl_df["fingerprints_df"].notna()].copy()

print("Shape after fingerprinting:", chembl_df.shape)
print(chembl_df.head(3))

if chembl_df.empty:
    raise ValueError("No valid molecules remained after fingerprint generation.")

# Build X and y
X = np.array(list(chembl_df["fingerprints_df"]), dtype=float)
y = chembl_df[["pIC50"]].values.astype(float)

print("X shape:", X.shape)
print("y shape:", y.shape)

input_dim = X.shape[1]


# =========================
# Train/test split
# =========================
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Shape of training data:", x_train.shape)
print("Shape of test data:", x_test.shape)



# =========================
# Final training
# =========================
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(x_train, y_train.ravel())

# =========================
# Evaluate on test set
# =========================
print("Evaluate the model on the test data")
y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f" mse: {mse:.2f}")
print(f" mae: {mae:.2f}")

# =========================
# Predict on test set
# =========================
print("First 5 predicted pIC50 values:")
for value in y_pred[:5]:
    print(f"{value:.2f}")

# =========================
# Scatter plot
# =========================
limits = (0, 15)
fig, ax = plt.subplots()
ax.scatter(y_pred.flatten(), y_test.flatten(), marker=".")
lin = np.linspace(*limits, 100)
ax.plot(lin, lin)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Predicted values")
ax.set_ylabel("True values")
ax.set_title("Scatter plot: pIC50 values")
ax.set_xlim(limits)
ax.set_ylim(limits)
plt.show()


# =========================
# Load external / unlabeled dataset
# =========================
external_data = pd.read_csv(EXTERNAL_FILE, index_col=0).reset_index(drop=True)
print("External data shape before fingerprinting:", external_data.shape)
print(external_data.head())

smiles_col = find_smiles_column(external_data)

# Convert external SMILES to fingerprints
external_data["fingerprints_df"] = external_data[smiles_col].apply(smiles_to_fp)
external_data = external_data[external_data["fingerprints_df"].notna()].copy()

print("External data shape after fingerprinting:", external_data.shape)
print(external_data.head(3))

if external_data.empty:
    raise ValueError("No valid molecules remained in external_data after fingerprinting.")

X_external = np.array(list(external_data["fingerprints_df"]), dtype=float)


# =========================
# Predict on external dataset
# =========================
predictions = model.predict(X_external)

predicted_pIC50 = pd.DataFrame(predictions, columns=["predicted_pIC50"])
predicted_pIC50_df = external_data.join(predicted_pIC50)

print(predicted_pIC50_df.head(3))

# Save predictions
predicted_pIC50_df.to_csv(PREDICTIONS_FILE)


# =========================
# Top 3 predicted compounds
# =========================
top3_drug = predicted_pIC50_df.nlargest(3, "predicted_pIC50")
print("Top 3 predicted compounds:")
print(top3_drug)

highest_pIC50 = top3_drug[smiles_col]
mols = [Chem.MolFromSmiles(smile) for smile in highest_pIC50]
pIC50_vals = top3_drug["predicted_pIC50"].tolist()
legends = [f"pIC50 value: {value:.2f}" for value in pIC50_vals]

img = Draw.MolsToGridImage(
    mols,
    molsPerRow=3,
    subImgSize=(450, 300),
    legends=legends,
)

# In a notebook this displays automatically; in script mode this may not.
# Save an image copy so the result is not lost.
img.save(DATA / "top3_predicted_molecules.png")
print("Saved molecule grid image to:", DATA / "top3_predicted_molecules.png")
```

---

**How to run this code on the UBELIX cluster?** <br> Firts, we made sure we were connected to the University network. Then, loging in:
```text
ssh lg23f014@submit03.unibe.ch
```
Then creating a working folder:
```text
mkdir t022
cd t022
```
To get acces to our code, we had to upload our file (using a separate terminal window).
```text
scp Mid_Term_Project.py lg23f014@submit02.unibe.ch:~/t022/
scp -r data lg23f014@submit02.unibe.ch:~/t022/
```
Since we are not using TensorFlow, we have to create a small custom conda environment of `rdkit`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib`.
```text
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda create -y -n t022rf python=3.10 rdkit scikit-learn pandas numpy matplotlib seaborn -c conda-forge
```
Now we can create our job:
```text
nano job.sh
```
```text
#!/bin/bash
#SBATCH --account=gratis
#SBATCH --partition=epyc2
#SBATCH --qos=job_gratis
#SBATCH --job-name="t022"
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate t022rf

python3 Mid_Term_Project.py
```
Submitting our job gave us the following results:
```text
sbatch job.sh
cat slurm-1672228.out
```
```text
Using target: CHEMBL2971
Shape of cleaned dataframe: (5429, 2)
                                                smiles     pIC50
614  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.327902
615  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.698970
616  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.638272
617  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  8.698970
618  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  9.508638
Shape after fingerprinting: (5429, 3)
                                                smiles  ...                                    fingerprints_df
614  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
615  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
616  CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3...  ...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...

[3 rows x 3 columns]
X shape: (5429, 167)
y shape: (5429, 1)
Shape of training data: (3800, 167)
Shape of test data: (1629, 167)
Evaluate the model on the test data
 mse: 0.78
 mae: 0.66
First 5 predicted pIC50 values:
7.47
6.59
8.38
8.30
8.68
External data shape before fingerprinting: (3, 1)
                                              SMILES
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...
External data shape after fingerprinting: (3, 2)
                                              SMILES                                    fingerprints_df
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ...
                                              SMILES  ... predicted_pIC50
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  ...        5.763049
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  ...        6.595376
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  ...        7.121351

[3 rows x 3 columns]
Top 3 predicted compounds:
                                              SMILES  ... predicted_pIC50
2  *c1cccc(OCCCCCCCCOc2cccc(N3C(=O)c4ccc(-c5cccc6...  ...        7.121351
1  *Oc1ccc(C(C)(C)c2ccc(Oc3ccc(C(=O)c4cccc(C(=O)c...  ...        6.595376
0  *Oc1ccc(C=NN=Cc2ccc(Oc3ccc(C(c4ccc(*)cc4)(C(F)...  ...        5.763049

[3 rows x 3 columns]
Saved molecule grid image to: /storage/homefs/lg23f014/t022/data/top3_predicted_molecules.png
```
The Random Forest achieved an MAE of 0.66, which is comparable or slightly better than the neural network model used locally. This shows that simpler models like Random Forest can perform competitively for ligand-based screening tasks. And the top 3 predicted molecules were:

<img width="1793" height="395" alt="Image" src="https://github.com/user-attachments/assets/fa7d6e83-3c6b-4e82-921b-fa78a8d13d56" />

---

**Final comparison**

|  | Local environment | UBELIX |
| :---: | :--- | :--- |
| Model | Network model | Random Forest model |
| MAE | 0.71 | 0.66 |

The neural network model was trained locally on my laptop, while the Random Forest model was executed on the UBELIX cluster. The neural network achieved an MAE of approximately 0.71, whereas the Random Forest model achieved a slightly better MAE of 0.66. This indicates that the Random Forest model provided more accurate predictions on the test set.

The difference in performance is likely due to the nature of the dataset, where tree-based models such as Random Forest often perform well on molecular fingerprint data. Additionally, the computational environment (laptop vs. cluster) did not significantly affect the results, as both models were able to train successfully and produce consistent predictions. Overall, the Random Forest model outperformed the neural network slightly, demonstrating that simpler models can be competitive or even superior for ligand-based screening tasks.
