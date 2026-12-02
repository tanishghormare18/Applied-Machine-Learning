# Applied Machine Learning — Project Documentation

> A hands-on collection of machine learning implementations using Python. This repository is organized around the Foundation of Machine Learning practical syllabus for Semester 5 (Academic Session 2026–27), with each practical developed as a documented, reproducible mini-project.

**Author:** Tanish Ghormare  
**Primary language:** Python  
**Environment:** Jupyter Notebook  
**Core libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn  
**Repository status:** In progress

---

## Table of Contents

1. [About the Repository](#1-about-the-repository)
2. [Purpose and Learning Outcomes](#2-purpose-and-learning-outcomes)
3. [Scope of the Collection](#3-scope-of-the-collection)
4. [Technology Stack](#4-technology-stack)
5. [Repository Structure](#5-repository-structure)
6. [Practical Index](#6-practical-index)
7. [Standard Project Workflow](#7-standard-project-workflow)
8. [Notebook Structure](#8-notebook-structure)
9. [Dataset Guidelines](#9-dataset-guidelines)
10. [Model Evaluation Guidelines](#10-model-evaluation-guidelines)
11. [Installation and Setup](#11-installation-and-setup)
12. [Running a Project](#12-running-a-project)
13. [Git and GitHub Workflow](#13-git-and-github-workflow)
14. [Code Quality and Reproducibility](#14-code-quality-and-reproducibility)
15. [Results and Reporting](#15-results-and-reporting)
16. [Limitations and Responsible Use](#16-limitations-and-responsible-use)
17. [Progress Tracking](#17-progress-tracking)
18. [Future Improvements](#18-future-improvements)
19. [Author](#19-author)

---

## 1. About the Repository

**Applied Machine Learning** is a collection of practical, problem-oriented machine learning implementations. It covers the typical workflow of an ML project: understanding a problem, preparing data, exploring patterns, training algorithms, evaluating results, and communicating findings.

The repository follows the Foundation of Machine Learning practical list for the 5th Semester, Academic Session 2026–27. The syllabus includes a pre-lab, ten practicals, a post-lab activity, and an open-ended lab.

Each practical is presented as an individual mini-project within one repository. This keeps the work easy to navigate while showing how different machine learning techniques can be applied to practical problems.

> **Important:** This repository is an educational and learning portfolio. Model outputs are experimental results on the selected datasets; they should not be treated as production decisions or professional advice.

## 2. Purpose and Learning Outcomes

The purpose of this repository is to:

- Practise the complete machine learning workflow using Python.
- Understand and implement supervised and unsupervised learning techniques.
- Prepare datasets through cleaning, encoding, and feature scaling.
- Apply regression and classification algorithms to suitable problems.
- Explore clustering and dimensionality reduction.
- Implement a basic reinforcement learning approach.
- Evaluate models using appropriate performance metrics and validation methods.
- Compare algorithms and explain their results.
- Maintain readable, reproducible notebooks and clear project documentation.

The collection supports the course outcomes described in the practical list:

- **CO1:** Apply supervised and unsupervised learning techniques for classification and clustering.
- **CO2:** Evaluate algorithm performance and recommend a suitable algorithm for a given scenario.
- **CO3:** Create a machine learning application to address a real-world problem.

## 3. Scope of the Collection

The repository is divided into the following learning areas:

| Area | Topics |
|---|---|
| Data preparation | Data cleaning, encoding, normalization, standardization |
| Data exploration | Summary statistics, visualizations, relationships and patterns |
| Supervised learning | Linear Regression, Logistic Regression, KNN, Decision Tree, Naive Bayes, SVM |
| Unsupervised learning | K-Means and Hierarchical Clustering |
| Dimensionality reduction | Principal Component Analysis (PCA) |
| Reinforcement learning | Q-Learning |
| Ensemble learning | Random Forest and AdaBoost |
| Model evaluation | Accuracy, Precision, Recall, F1-score and Cross-Validation |
| Applied ML | Weather analytics and an open-ended problem |

The exact algorithms and tasks implemented in each practical are described in the [Practical Index](#6-practical-index).

## 4. Technology Stack

| Tool / Library | Role in the repository |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Interactive environment for experiments and explanations |
| NumPy | Numerical operations and array handling |
| Pandas | Data loading, cleaning and manipulation |
| Matplotlib | Charts and plots |
| Seaborn | Statistical data visualizations |
| Scikit-learn | Preprocessing, ML algorithms, pipelines and evaluation |
| Git | Local version control |
| GitHub | Hosting, documenting and sharing the repository |

Library versions used for the completed experiments should be recorded in `requirements.txt`.

## 5. Repository Structure

The planned structure is:

```text
Applied-Machine-Learning/
│
├── README.md
├── PROJECT_DOCUMENTATION.md
├── PROJECT_PROGRESS.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── 00-Pre-Lab/
│   ├── README.md
│   └── Python_Libraries_Exploration.ipynb
│
├── 01-Data-Preprocessing/
│   ├── README.md
│   ├── Data_Preprocessing.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 02-Customer-Purchase-Prediction/
│   ├── README.md
│   ├── Customer_Analytics.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 03-Student-Performance-Prediction/
│   ├── README.md
│   ├── KNN_Model.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 04-Loan-Approval-Prediction/
│   ├── README.md
│   ├── Decision_Tree_Naive_Bayes.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 05-Customer-Churn-Prediction/
│   ├── README.md
│   ├── SVM_Model.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 06-Customer-Segmentation/
│   ├── README.md
│   ├── Clustering.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 07-PCA-Feature-Reduction/
│   ├── README.md
│   ├── PCA_Model.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 08-Q-Learning-Study-Strategy/
│   ├── README.md
│   ├── Q_Learning.ipynb
│   └── outputs/
│
├── 09-Credit-Risk-Prediction/
│   ├── README.md
│   ├── Random_Forest_AdaBoost.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 10-ML-Model-Comparison/
│   ├── README.md
│   ├── Model_Evaluation.ipynb
│   ├── dataset/
│   └── outputs/
│
├── 11-Post-Lab-Weather-Analytics/
│   ├── README.md
│   ├── Weather_Analytics.ipynb
│   ├── dataset/
│   └── outputs/
│
└── 12-Open-Ended-ML-Project/
    ├── README.md
    ├── Main_Project.ipynb
    ├── dataset/
    └── outputs/
```

This is the intended structure. Folders and files can be added as each project begins. Empty `dataset/` and `outputs/` folders may need a placeholder file (for example, `.gitkeep`) to appear in Git.

### What the main files and folders are for

- `README.md`: Short landing page, repository summary and links to projects.
- `PROJECT_DOCUMENTATION.md`: This detailed guide to the repository and its workflow.
- `PROJECT_PROGRESS.md`: Current status of each practical.
- `requirements.txt`: Python package dependencies.
- `.gitignore`: Files and folders Git should not track.
- `LICENSE`: Terms for reuse of the original code, if a license is selected.
- Each project `README.md`: Project-specific aim, dataset, method, results and instructions.
- `dataset/`: Dataset files, when redistribution is permitted and file size is suitable.
- `outputs/`: Useful plots, exported tables or other generated results.

## 6. Practical Index

The titles below connect the course practicals to real-world application themes. The application examples are project framing; the specific dataset, features, target, and implementation details must be selected and documented during each practical.

| Folder | Practical / Project | Main technique and task |
|---|---|---|
| `00-Pre-Lab` | Python Libraries and Notebook Environment | Explore NumPy, Pandas, Matplotlib, Scikit-learn and Jupyter Notebook |
| `01-Data-Preprocessing` | Healthcare, Retail or Education Data Preparation | Clean data, encode categories and normalize features to explore patterns and relationships |
| `02-Customer-Purchase-Prediction` | Customer Analytics | Linear Regression to estimate purchase amount and Logistic Regression to predict purchase likelihood; evaluate each task with suitable metrics |
| `03-Student-Performance-Prediction` | Student Performance Classification | K-Nearest Neighbours (KNN) to identify academic performance levels |
| `04-Loan-Approval-Prediction` | Decision Support System | Implement and compare Decision Tree and Naive Bayes for an appropriate application such as loan approval |
| `05-Customer-Churn-Prediction` | Customer Churn Classification | Support Vector Machine (SVM); examine different random states and performance metrics |
| `06-Customer-Segmentation` | Online Shopper Grouping | Compare K-Means and Hierarchical Clustering using suitable shopping-behaviour features |
| `07-PCA-Feature-Reduction` | Dimensionality Reduction | Apply PCA to a high-dimensional dataset and evaluate its effect on model performance and generalization, including the specified regularization techniques |
| `08-Q-Learning-Study-Strategy` | Study Strategy Learning | Build a simple Q-Learning model to learn a study strategy that aims to maximize marks in a defined environment |
| `09-Credit-Risk-Prediction` | Ensemble Model Comparison | Implement and compare Random Forest and AdaBoost for a suitable prediction task |
| `10-ML-Model-Comparison` | Model Evaluation | Compare multiple ML models using Accuracy, Precision, Recall, F1-score and Cross-Validation |
| `11-Post-Lab-Weather-Analytics` | Weather Analytics | Rain prediction (classification), rainfall amount estimation (regression), weather-pattern discovery (clustering), and model recommendation |
| `12-Open-Ended-ML-Project` | Real-World AI/ML Solution | Identify a real-world problem and propose a solution using AI-assisted tools |

### Notes on the practicals

- Practical 2 contains two different prediction tasks: regression and classification. They require separate target definitions and suitable evaluation metrics.
- Practical 4 requires a comparison of Decision Tree and Naive Bayes; the selected application and dataset should support the target being predicted.
- Practical 7 should document both the effect of PCA and the evaluation approach for regularization/generalization.
- Practical 8 requires a clearly defined learning environment: states, actions, rewards and a learning policy.
- Practical 10 should use a consistent dataset and evaluation procedure when comparing models, where appropriate.
- The post-lab is a combined weather analytics activity with classification, regression and clustering components.

## 7. Standard Project Workflow

Each project should follow a consistent workflow. Not every step applies in exactly the same way to every algorithm, but the reasoning and decisions should be documented.

1. **Understand the problem**
   - State the real-world problem.
   - Define the objective and intended prediction or analysis.
   - Identify whether the task is regression, classification, clustering, dimensionality reduction or reinforcement learning.

2. **Select and understand the dataset**
   - Record the dataset name, source and license.
   - Inspect its rows, columns, data types and size.
   - Identify features and, for supervised tasks, the target variable.

3. **Explore the data**
   - Inspect summary statistics.
   - Check missing values, duplicates and unusual values.
   - Visualize useful distributions and relationships.

4. **Prepare the data**
   - Clean or impute missing values where appropriate.
   - Encode categorical features.
   - Scale numerical features when required by the algorithm.
   - Split data into training and testing sets for supervised evaluation.

5. **Build the model**
   - Explain why the selected algorithm is suitable for the task.
   - Train the model using training data.
   - Record relevant parameters and random seeds.

6. **Evaluate the model**
   - Select metrics appropriate to the task.
   - Use validation or cross-validation where suitable.
   - Inspect errors and limitations, not only the headline score.

7. **Interpret and communicate**
   - Present relevant charts and tables.
   - Explain what the results indicate.
   - State limitations and possible improvements.

8. **Document and publish**
   - Ensure the notebook runs from top to bottom.
   - Update the project's README.
   - Save useful outputs.
   - Commit and push the completed work to GitHub.

## 8. Notebook Structure

Use a consistent structure for the notebooks so readers can follow the experiment.

1. Title and practical number
2. Aim (retain the meaning of the college practical aim)
3. Problem statement and objectives
4. Theory / algorithm overview
5. Required libraries
6. Dataset source and description
7. Data loading and initial inspection
8. Data preprocessing
9. Exploratory Data Analysis (where relevant)
10. Model or algorithm implementation
11. Evaluation and results
12. Interpretation and key observations
13. Limitations or possible improvements
14. Conclusion

Use Markdown cells for explanations and code cells for executable code. Add short comments where they clarify important implementation decisions. Avoid unnecessary output and duplicated code.

## 9. Dataset Guidelines

Use public datasets from reputable sources. Possible sources include:

- [Kaggle Datasets](https://www.kaggle.com/datasets)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/)
- [Google Dataset Search](https://datasetsearch.research.google.com/)
- [Open-Meteo](https://open-meteo.com/) for suitable weather data and historical weather information

For every dataset, document:

- Dataset name and original source URL.
- Publisher or creator, if available.
- License and conditions of use.
- Date accessed or downloaded.
- Target variable and important features.
- Any filtering, sampling or transformations performed.

### Dataset handling rules

- Do not upload private, confidential or personally identifiable information.
- Check the dataset license before redistributing the raw data.
- If redistribution is not allowed, provide the source link and download instructions instead.
- Avoid committing large datasets. Consider Git LFS or an external dataset source when appropriate.
- Do not silently modify source data; document preprocessing steps in the notebook.

## 10. Model Evaluation Guidelines

Evaluation must match the type of ML task.

### Classification

Common metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC, when appropriate

For imbalanced classes, do not rely on accuracy alone. Discuss class distribution and the trade-offs between precision and recall.

### Regression

Common metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Explain the units and meaning of the errors in the context of the target variable.

### Clustering

Possible evaluation and interpretation methods:

- Silhouette score, when appropriate.
- Cluster sizes and feature profiles.
- Visualizations of clusters.
- Domain-based interpretation of the groups.

A cluster plot alone does not prove that the clusters are meaningful.

### Dimensionality reduction

For PCA, report:

- Number of original features.
- Number of retained components.
- Explained variance per component.
- Cumulative explained variance.
- Model performance before and after transformation, where relevant.

### Reinforcement learning

For Q-Learning, document:

- States and actions.
- Reward design.
- Learning rate and discount factor.
- Exploration strategy.
- Training episodes.
- Reward progression and the learned policy.

### Validation and data leakage

- Keep test data separate from model fitting and model selection.
- Fit preprocessing transformations on training data only.
- Use a pipeline where it helps prevent leakage.
- Use stratified splitting for classification when appropriate.
- Set and record random seeds for reproducibility.
- Choose cross-validation appropriate to the data and task. For time-dependent data, avoid random splitting that leaks future information into the past.

## 11. Installation and Setup

### Prerequisites

Install:

- Python (preferably Python 3.11 or 3.12 for a consistent learning environment).
- Git.
- Jupyter Notebook or JupyterLab.
- A code editor such as Visual Studio Code (optional).

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Applied-Machine-Learning.git
cd Applied-Machine-Learning
```

Replace `YOUR_USERNAME` with the GitHub account that owns the repository.

### Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

If `requirements.txt` is present and up to date:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For an initial setup before the project's dependency file is finalized:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter ipykernel joblib
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name applied-ml --display-name "Python (Applied ML)"
```

Start Jupyter:

```bash
jupyter notebook
```

Select the `Python (Applied ML)` kernel when opening a notebook.

## 12. Running a Project

1. Clone or pull the latest repository version.
2. Activate the virtual environment.
3. Install the dependencies.
4. Open the required project folder.
5. Read that project's `README.md` for dataset instructions.
6. Open the `.ipynb` notebook in Jupyter.
7. Select the correct Python kernel.
8. Follow the notebook from the first cell to the last cell.
9. Check that the outputs and results are generated successfully.

Some projects may require a dataset download or additional setup. Follow the project-specific instructions rather than assuming every notebook uses the same input file.

## 13. Git and GitHub Workflow

Use Git to track meaningful changes and keep the repository up to date.

Check the working tree:

```bash
git status
```

Stage changes:

```bash
git add .
```

Commit with a descriptive message:

```bash
git commit -m "Add Practical 01 - Data Preprocessing"
```

Push to GitHub:

```bash
git push origin main
```

Example commit messages:

```text
Add pre-lab Python library exploration
Add Practical 01 data preprocessing notebook
Document customer purchase prediction results
Update dataset source and project README
Fix preprocessing and evaluation workflow
```

Do not commit virtual environments, API keys, passwords, local configuration secrets, cache folders or unnecessary temporary files.

## 14. Code Quality and Reproducibility

The following practices should be followed throughout the repository:

- Use clear variable and function names.
- Keep notebooks organized and execute cells in order.
- Explain important decisions in Markdown.
- Avoid unnecessary repetition and unused code.
- Record library versions in `requirements.txt`.
- Set random seeds where relevant and explain what they control.
- Keep data preprocessing and model evaluation free from data leakage.
- Save only useful, reproducible outputs.
- Check that notebooks work from a fresh kernel.
- Do not claim a result that has not been produced by the notebook.

A simple `.gitignore` for this Python repository can include:

```gitignore
# Virtual environments
.venv/
venv/
env/

# Python cache
__pycache__/
*.py[cod]

# Jupyter temporary files
.ipynb_checkpoints/

# Environment variables and secrets
.env
.env.*

# Operating system files
.DS_Store
Thumbs.db

# Editor settings (optional)
.vscode/
```

If a project requires a tracked configuration example, provide a safe `.env.example` containing placeholder values only. Never commit real credentials.

## 15. Results and Reporting

Every completed project should report actual results, not expected or invented values.

Where appropriate, include:

- Dataset dimensions and target distribution.
- Important preprocessing decisions.
- Algorithm and key parameters.
- Evaluation metrics.
- A confusion matrix or suitable regression / clustering visualization.
- Comparison with a baseline or another model, when relevant.
- Key observations.
- Limitations and possible improvements.

Store useful figures in the relevant project's `outputs/` directory and link to them from the project's README. Keep notebook outputs visible in GitHub when they are useful and do not make the notebook unnecessarily large.

## 16. Limitations and Responsible Use

This repository is intended for education and experimentation.

- A high test score on one dataset does not guarantee good performance on new data.
- Public datasets can contain sampling bias, missing information or outdated patterns.
- Predictions in areas such as healthcare, lending and education can affect people. These examples are for learning and are not suitable for real decisions without extensive validation, domain expertise, fairness assessment, privacy safeguards and appropriate oversight.
- Do not use sensitive personal data without a valid legal basis and appropriate safeguards.
- Clearly state when data is synthetic, sampled or simulated.
- Report limitations honestly and avoid overstating model capabilities.

## 17. Progress Tracking

Project completion should be tracked in `PROJECT_PROGRESS.md`.

Suggested statuses:

- **Not Started:** Work has not begun.
- **In Progress:** Implementation or documentation is underway.
- **Completed:** Notebook runs successfully, results are checked, project README is complete, and changes are pushed to GitHub.

A project should not be marked completed merely because code has been written. It should be tested and documented.

## 18. Future Improvements

Possible improvements after the syllabus implementations are complete:

- Add interactive demonstrations using Streamlit.
- Build simple APIs for selected trained models.
- Add model serialization and loading examples using Joblib.
- Add automated checks for notebook execution.
- Improve visual reporting and experiment comparison.
- Explore additional datasets and algorithms.
- Deploy selected projects where deployment adds genuine value.
- Add tests and stronger project-level documentation.

These are future possibilities, not claims about features already implemented.

## 19. Author

**Tanish Ghormare**  
B.Tech — Computer Science and Engineering (Data Science)  
S. B. Jain Institute of Technology, Management & Research, Nagpur

- GitHub: [tanishghormare18](https://github.com/tanishghormare18)
- LinkedIn: [Tanish Ghormare](https://www.linkedin.com/in/tanish-ghormare/)

---

## Documentation Maintenance

Update this document whenever the repository structure, setup process, project list or shared workflow changes. Keep project-specific implementation details and measured results in each project's own README and notebook.

**Last updated:** December 2026
