#!/usr/bin/env python
# coding: utf-8

# Script version of smart_building_occupancy.ipynb (exported with: jupyter nbconvert --to script).
# The notebook is the main file. This script runs the same code from top to bottom:
#     python smart_building_occupancy.py
# Figures are saved to figures/ and tables to results/ instead of being shown.
import matplotlib
matplotlib.use("Agg")                     # no plot windows when run as a script
from IPython.display import display       # display() exists in Jupyter; in a script it comes from IPython

# # Privacy-Preserving Smart Building Occupancy Detection Using Environmental Sensor Fusion and Machine Learning
# ## Complete project: Part I (Data Preparation and EDA) and Part II (Machine Learning)
# 
# ## 1. Project Overview
# 
# **Problem.** Lighting, ventilation and cooling often run in empty rooms. A building that knows whether a room is occupied could react. Cameras could tell, but they raise privacy concerns.
# 
# **Task.** Detect room occupancy (**0 = unoccupied, 1 = occupied**) from environmental measurements: temperature, relative humidity, light, CO₂ and the derived humidity ratio.
# 
# **Privacy qualification.** No camera images are used as model **inputs**. However, several datasets created their occupancy **labels** with cameras or images, and occupancy data itself can reveal personal routines. The claim is therefore "less invasive than cameras", not "fully private".
# 
# **Structure of this notebook**
# 
# | Section | Content |
# |---|---|
# | 1-2 | Project overview, objective and research questions |
# | **Part I** | |
# | 3.1-3.5 | Data collection, understanding, cleaning, preprocessing, exploratory data analysis |
# | 3.6 | Analytical findings and implications for Part II |
# | Appendices A-C | Supplementary Part I experiments (imputation test, sensor reaction time, energy and ventilation) |
# | **Part II** | |
# | 4 | Objective and research questions of the machine-learning part |
# | 5.1-5.8 | Problem definition, data preparation for modelling, model selection, training, evaluation, comparison, best model, interpretation |
# | 5.9 | **One universal model for any room**: trained on the strong datasets, tested on buildings it has never seen |
# | 6 | Final models: saving and demonstration (6.5: the universal model used by the website) |
# | 7 | Quality-control checks |
# | 8 | Conclusions and limitations |
# | Appendices D-H | Supplementary Part II experiments |
# 
# **How to run:** Kernel → Restart & Run All (Colab: Runtime → Restart session and run all). Part I takes about 2 minutes, Part II about 20 minutes (most of it in 5.6.3). The raw data of all seven datasets are in `data/occupancy_data_raw.zip`, which the notebook unpacks by itself, so no internet connection is needed. **In Google Colab, run the setup cell below first:** it downloads the repository from GitHub.
# 
# **Where the outputs go:** figures in `figures/part1` and `figures/part2`, tables in `results/part1` and `results/part2`, saved models in `models/`, cleaned data in `data/processed/`.

# ## 2. Objective and Research Questions
# 
# **Objective of Part I.** To describe and compare the quality and occupancy-related behaviour of environmental sensor data collected from seven independently published office, university and laboratory datasets, and to prepare each dataset in a common, documented format for later machine-learning evaluation.
# 
# **Research questions of Part I (descriptive).** Part II (Section 4) has its own, predictive research questions; to avoid confusion they are written there as RQ1-RQ4 of Part II.
# 
# | | Question | Answered in |
# |---|---|---|
# | RQ1 | How do environmental sensor measurements differ between occupied and unoccupied periods within each dataset? | Part I (3.5.3, 3.5.4) |
# | RQ2 | Which environmental measurements show the strongest relationships with occupancy, and are these relationships consistent across datasets? | Part I (3.5.5, 3.5.7) |
# | RQ3 | How do sensor measurements and occupancy patterns vary between rooms and buildings? | Part I (3.5.6, 3.5.8) |
# | Extra | How reliable and comparable are the occupancy labels of the seven datasets? | Part I (3.2.3, 3.5.2) |
# | → | Does combining sensors help, and do models work on later time periods? | Part II, Section 4 (RQ1-RQ4 of Part II) |
# 
# **Dataset roles and the "separate analysis" rule**
# 
# | Role | Datasets | Reason |
# |---|---|---|
# | Primary | UCI, ROBOD, Graz | all four sensors; reliable labels |
# | Secondary | Aalborg, OU44, Munich | Aalborg: 43% of labels missing, the least stable labels (3.5.2), no humidity. OU44: lecture room and study zones whose camera counts show people even at night (3.5.6). Munich: labels typed in by the occupants, no real dates published, only 2 offices |
# | Supplementary | Aalto | small laboratory campaigns, no light, undocumented time zone |
# 
# - The seven datasets are stored in **one common table** only for organisation and for comparison.
# - Every statistic below is computed **per dataset** (or per room), never on all datasets pooled together, because the labels were produced in different ways.
# 
# **Scope of Part I.** Collection, understanding, integration, cleaning, transformation, quality validation and EDA. No machine learning. The train/test split, scaling, encoding, class balancing and feature selection are learned from training data, so they belong to **Part II** (see 3.4.6).
# 
# **Tags used in the text**
# - **[Doc]**: stated by the dataset authors.
# - **[Computed]**: calculated in this notebook.
# - **[Assumption]**: our own documented decision.
# 
# > After changing any cell, use **Kernel → Restart & Run All** (Colab: **Runtime → Restart session and run all**). Later cells use variables from earlier cells.

# ### Setup for Google Colab (skip on your own computer)
# 
# The notebook needs the project folder (the raw data in `data/`, and the `models/` and `webapp/` folders). On your own computer you open the notebook inside that folder, so this cell does nothing. In Colab, it downloads the repository from GitHub and works inside it.

# In[1]:


# Google Colab only: download the project from GitHub and work inside its folder. On a computer this cell does nothing.
import os
import sys
import subprocess

GITHUB_REPOSITORY = "https://github.com/YOUR-GITHUB-USERNAME/smart-building-occupancy-ml.git"
if "google.colab" in sys.modules:
    if not os.path.exists("smart-building-occupancy-ml"):
        subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPOSITORY], check=True)
    os.chdir("smart-building-occupancy-ml")
    print("Running in Colab, project folder:", os.getcwd())
else:
    print("Running on a computer, project folder:", os.getcwd())


# In[2]:


import json
import time
import zipfile
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import joblib
import sklearn

# Part II (machine learning)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             roc_auc_score, average_precision_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # small MLPs may stop before full convergence
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")  # scikit-learn >= 1.10 renames C to alpha = 1/C; C (as taught) still works
SEED = 42                                   # fixed seed -> the same random sample and the same models in every run
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
print("Python", platform.python_version(), "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "| matplotlib", plt.matplotlib.__version__)


# In[3]:


# Project folders (relative paths). If the notebook runs inside "notebooks/", the project root is one level up.
if Path.cwd().name == "notebooks":
    ROOT = Path.cwd().parent
else:
    ROOT = Path.cwd()
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures" / "part1"
TABLES = ROOT / "results" / "part1"
for folder in [RAW, PROCESSED, FIGURES, TABLES]:
    folder.mkdir(parents=True, exist_ok=True)

# The raw data of all seven datasets: data/occupancy_data_raw.zip is unpacked once into data/raw (then no internet is needed)
bundle = ROOT / "data" / "occupancy_data_raw.zip"
if not bundle.exists():
    bundle = ROOT / "occupancy_data_raw.zip"             # also accepted next to the notebook
if bundle.exists() and not (RAW / "munich").exists():          # "munich" = one of the folders of the added datasets
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(ROOT)
    print("Unpacked the bundled raw data")
print("Project root:", ROOT)


# In[4]:


DATASETS = ["UCI", "ROBOD", "Aalborg", "Graz", "Aalto",   # the five original datasets
            "OU44", "Munich"]                             # two datasets added later
SENSORS = ["temperature", "humidity", "light", "co2"]
COLORS = {"UCI": "#257de0", "ROBOD": "#f47230", "Aalborg": "#00b894", "Graz": "#f2a600", "Aalto": "#6a4ce2",
          "OU44": "#e84393", "Munich": "#8d6e63"}
EMPTY_COLOR = "#257de0"
OCCUPIED_COLOR = "#f47230"

def save_figure(name):
    # Save the current Matplotlib figure as figures/part1/<name>.png (Part II: figures/part2)
    plt.savefig(FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")

def make_panels(n_panels, n_columns=4, width=5.2, height=3.8):
    # A grid of small plots (one per dataset). Returns the figure and a flat list of the first n_panels axes;
    # panels that are not needed are switched off.
    n_rows = int(np.ceil(n_panels / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(width * n_columns, height * n_rows), squeeze=False)
    axes = axes.flatten()
    for ax in axes[n_panels:]:
        ax.axis("off")
    return fig, list(axes[:n_panels])


# # Part I: Data Preparation and Exploratory Data Analysis
# 
# ## 3. Main Tasks of Part I
# The numbering follows the project description:
# 
# | Project description | Notebook section |
# |---|---|
# | 3.1 Data Collection | sources, licences, downloads, file check |
# | 3.2 Data Understanding | structure, types, statistics, labels, quality problems |
# | 3.3 Data Cleaning | inconsistent formats (time, columns, units), types, duplicates, invalid values, data-entry errors, outliers |
# | 3.4 Data Transformation and Preprocessing | date/time aggregation, missing values and imputation, derived variables, features, steps deferred to Part II, quality validation |
# | 3.5 Exploratory Data Analysis | univariate, bivariate, multivariate, temporal and room-level analysis |
# | 3.6 Analytical Findings | answers to the research questions, limitations, implications for Part II |
# 
# Three supplementary experiments are in **Appendices A-C** at the end of Part I (just before Section 4).

# ## 3.1 Data Collection
# 
# **Purpose:** obtain the seven datasets from their official sources, and record where every file comes from.
# 
# | Dataset | Role | Authors | Licence | Rooms | Period | Sampling | Sensors | Ground truth |
# |---|---|---|---|---|---|---|---|---|
# | UCI Occupancy Detection | primary | Candanedo & Feldheim (2016) | CC BY 4.0 | 1 office, Belgium | Feb 2015 | 1 min | T, RH, light, CO₂ | Binary, from photos |
# | ROBOD | primary | Tekler et al. (2022) | No licence file | 5 rooms, Singapore | Sep-Dec 2021 | 5 min | T, RH, light, CO₂ | Presence + count, camera |
# | Aalborg six offices | secondary | Melgaard et al. (2024) | CC BY 4.0 | 6 offices, Denmark | Feb-Dec 2023 | 5 min | T, light, CO₂ (**no RH**) | Count, camera + YOLOv5 |
# | Graz offices | primary | Siegl et al. (2024) | AGPL-3.0 | 2 offices (6 and 2 workplaces), Austria | Sep-Dec 2023 | 5 min | T, RH, light, CO₂ | Count, manual image labels |
# | Aalto ventilation lab | supplementary | Mikala, Xu & Huotari (2026) | CC BY 4.0 | 1 lab office, Finland, 3 campaigns | 2024-2025 | 1 min | T, RH, CO₂ (**no light**) | Count: camera (file 1), manual (files 2-3) [Doc] |
# | OU44 (ASHRAE study 04) | secondary | Schwee et al. (2019); Dong et al. (2022) | Not stated (paper CC BY 4.0) | 1 lecture room + 2 study zones, Denmark | Mar 2018-Feb 2019 | 1 min | T, RH, light, CO₂ | Count, stereo cameras at the doors |
# | Munich offices | secondary | Banihashemi et al. (2024) | CC BY 4.0 | 2 double offices, Germany | 100 days (dates not published) | 1 min | T, RH, light, CO₂ | 0/1, entered by the occupants |
# 
# **Why these seven**
# - They are **independent** sources: different buildings, climates, sensors and labelling methods. This makes it possible to study how well patterns transfer.
# - **OU44 and Munich were added later** because they measure **all four sensors** (temperature, humidity, light and CO₂), like the primary datasets, and add two more countries and two more labelling methods (door cameras, occupants' own records).
# - Rooms inside one source (for example the 6 Aalborg offices) are parts of **one** dataset, not separate datasets.
# - Two other candidates were rejected:
#   - Danish apartments: logbook labels, only 7 days.
#   - UCI #864: a staged 4-day experiment without humidity.
# 
# **Acquisition methods actually used**
# 
# | Method | Used for |
# |---|---|
# | Direct file download (HTTP GET) | UCI ZIP archive, 5 ROBOD CSV files, Zenodo files |
# | ZIP extraction | UCI, Graz, OU44 (2 files from the ASHRAE archive), Munich |
# | Zenodo REST API (JSON) | Record metadata (DOI, licence) and file sizes, used to verify the downloads |
# | Figshare REST API (JSON) | OU44: metadata, licence, download link and size of the ASHRAE archive |
# | Mendeley Data API (JSON + ZIP) | Munich: metadata, licence, file list, and the dataset as one ZIP |
# 
# - Raw files are saved in `data/raw/` and never changed.
# - A file that already exists is not downloaded again, so the notebook also runs offline from `data/occupancy_data_raw.zip`.
# - Aalborg also publishes a two-week Excel excerpt (`.xlsx`) of the same CSV. It adds no new data, so it is not used.
# - ROBOD and the ASHRAE archive (OU44) have no licence file. They are cited and used only for non-commercial coursework.

# In[5]:


HEADERS = {"User-Agent": "occupancy-student-project (university coursework, non-commercial)"}

def download_file(url, path):
    # Download `url` into `path`, unless the file is already there
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return "already present"
    response = requests.get(url, headers=HEADERS, timeout=300)
    response.raise_for_status()                     # stop on 403, 404, 429, 5xx
    path.write_bytes(response.content)
    time.sleep(1)                                   # polite pause between requests
    return "downloaded"

acquisition_log = []      # one row per file
failed = []               # steps that did not work (for example: no internet)


# ### 3.1.1 UCI and ROBOD: direct download

# In[6]:


uci_url = "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip"
uci_zip = RAW / "uci" / "occupancy_detection.zip"
try:
    status = download_file(uci_url, uci_zip)
    acquisition_log.append(["UCI", uci_zip.name, uci_url, status])
except requests.RequestException as error:
    failed.append(["UCI", uci_zip.name, str(error)])

if uci_zip.exists():
    with zipfile.ZipFile(uci_zip) as archive:
        archive.extractall(RAW / "uci")
        print("Files in the UCI ZIP:", archive.namelist())


# In[7]:


for room in range(1, 6):
    url = f"https://raw.githubusercontent.com/ideas-lab-nus/robod/master/Data/combined_Room{room}.csv"
    path = RAW / "robod" / f"combined_Room{room}.csv"
    try:
        status = download_file(url, path)
        acquisition_log.append(["ROBOD", path.name, url, status])
    except requests.RequestException as error:
        failed.append(["ROBOD", path.name, str(error)])


# ### 3.1.2 Aalborg, Graz and Aalto: Zenodo REST API
# **Steps**
# 1. GET the record from `https://zenodo.org/api/records/<id>`.
# 2. Check the status code.
# 3. Save the JSON answer.
# 4. Read the DOI, licence and file sizes.
# 5. Download the files.
# 6. Check each file's size against the API.

# In[8]:


ZENODO_RECORDS = {"Aalborg": "10673763", "Graz": "11573783", "Aalto": "18299691"}

zenodo_info = []
file_sizes = {}                 # file name -> size in bytes, as reported by the API
for dataset, record_id in ZENODO_RECORDS.items():
    json_file = RAW / dataset.lower() / f"zenodo_record_{record_id}.json"
    json_file.parent.mkdir(parents=True, exist_ok=True)
    if not json_file.exists():
        try:
            response = requests.get(f"https://zenodo.org/api/records/{record_id}", headers=HEADERS, timeout=60)
            response.raise_for_status()
            json_file.write_text(response.text, encoding="utf-8")
        except requests.RequestException as error:
            failed.append([dataset, f"Zenodo record {record_id}", str(error)])
            continue
    record = json.loads(json_file.read_text(encoding="utf-8"))
    for file_entry in record["files"]:
        file_sizes[file_entry["key"]] = file_entry["size"]
    zenodo_info.append({"dataset": dataset, "doi": record["doi"], "licence": record["metadata"]["license"]["id"],
                        "title": record["metadata"]["title"][:60]})

pd.DataFrame(zenodo_info)


# In[9]:


ZENODO_FILES = {"Aalborg": ["dataset__2023_02_27__2023_12_31.csv"],
                "Graz": ["occupancy-detection-dataset.zip"],
                "Aalto": ["training_data_1.csv", "training_data_2.csv", "ventilation_test.csv"]}

for dataset, names in ZENODO_FILES.items():
    for name in names:
        url = f"https://zenodo.org/records/{ZENODO_RECORDS[dataset]}/files/{name}?download=1"
        path = RAW / dataset.lower() / name
        try:
            status = download_file(url, path)
            size_ok = path.stat().st_size == file_sizes.get(name)
            acquisition_log.append([dataset, name, url, f"{status}, size matches API: {size_ok}"])
        except requests.RequestException as error:
            failed.append([dataset, name, str(error)])

graz_zip = RAW / "graz" / "occupancy-detection-dataset.zip"
if graz_zip.exists():
    with zipfile.ZipFile(graz_zip) as archive:
        archive.extractall(RAW / "graz" / "extracted")


# ### 3.1.3 OU44 (Denmark): Figshare REST API
# OU44 is a university building of the University of Southern Denmark in Odense (Schwee et al., 2019): one lecture room and two study zones, 44 days in spring 2018, with temperature, humidity, light, CO₂ and a **people count from stereo cameras** [Doc].
# - Its own Figshare release replaces the real dates by random day numbers. The same data with the **real dates** is part of the ASHRAE Global Occupant Behavior Database (Dong et al., 2022), as study **04** [Doc]. That copy is used, so weekdays and the clock time are known.
# - The ASHRAE database is one ZIP archive (about 575 MB) on Figshare. The Figshare API gives the title, DOI, licence and the download link. Only the two OU44 files are extracted; if they are already present (for example from `data/occupancy_data_raw.zip`), nothing is downloaded.
# - **Licence:** the Figshare record states no licence (like ROBOD); the database paper is CC BY 4.0. Used for non-commercial coursework with citation.

# In[10]:


FIGSHARE_ARTICLE = "16920118"
OU44_FILES = ["in-situ/04/Indoor_Measurement.csv", "in-situ/04/Occupant_Number_Measurement.csv"]
ashrae_folder = RAW / "ashrae"
ashrae_folder.mkdir(parents=True, exist_ok=True)

# Steps as for Zenodo: GET the record, check the status, save the JSON, read DOI and licence
json_file = ashrae_folder / f"figshare_article_{FIGSHARE_ARTICLE}.json"
if not json_file.exists():
    try:
        response = requests.get(f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}", headers=HEADERS, timeout=60)
        response.raise_for_status()
        json_file.write_text(response.text, encoding="utf-8")
    except requests.RequestException as error:
        failed.append(["OU44", f"Figshare article {FIGSHARE_ARTICLE}", str(error)])

if json_file.exists():
    article = json.loads(json_file.read_text(encoding="utf-8"))
    licence = article["license"]["name"]
    if licence is None:
        licence = "not stated"
    zenodo_info.append({"dataset": "OU44 (ASHRAE study 04)", "doi": article["doi"], "licence": licence,
                        "title": article["title"][:60]})
    print("Figshare:", article["title"], "| DOI:", article["doi"], "| licence:", licence)

    # Download the ZIP only if an OU44 file is missing, check its size, extract only the two OU44 files
    missing = [name for name in OU44_FILES if not (ashrae_folder / name).exists()]
    if len(missing) > 0:
        zip_entry = [entry for entry in article["files"] if entry["name"].endswith("Database.zip")][0]
        ashrae_zip = ashrae_folder / zip_entry["name"]
        try:
            status = download_file(zip_entry["download_url"], ashrae_zip)
            size_ok = ashrae_zip.stat().st_size == zip_entry["size"]
            acquisition_log.append(["OU44", zip_entry["name"], zip_entry["download_url"], f"{status}, size matches API: {size_ok}"])
            with zipfile.ZipFile(ashrae_zip) as archive:
                for name in missing:
                    archive.extract(name, ashrae_folder)
        except requests.RequestException as error:
            failed.append(["OU44", zip_entry["name"], str(error)])
    for name in OU44_FILES:
        if (ashrae_folder / name).exists():
            acquisition_log.append(["OU44", name, "extracted from the Figshare ZIP", "present"])


# ### 3.1.4 Munich offices (Germany): Mendeley Data API
# The Munich dataset (Banihashemi et al., 2024) is published on **Mendeley Data** (ID `v7kw9ycccp`, version 2) under CC BY 4.0 [Doc]: 2 double-occupied university offices of the Munich University of Applied Sciences, 1-minute temperature, humidity, light and CO₂ (plus sound level, an IAQ index and a window contact), and occupancy **written down by the occupants** with a button on the desk [Doc].
# - **Step 1:** the public API `https://data.mendeley.com/public-api/datasets/<id>` returns JSON with the title, version, licence and the file list with sizes. The JSON is saved next to the data.
# - **Step 2:** the files are downloaded as **one ZIP** from the API's ZIP endpoint. (The single-file links of the website are protected against automatic downloads, so the official ZIP endpoint is used.)
# - **Step 3:** the two CSV files (one per office) are extracted.

# In[11]:


MENDELEY_ID = "v7kw9ycccp"
MENDELEY_VERSION = 2
munich_folder = RAW / "munich"
munich_folder.mkdir(parents=True, exist_ok=True)

# Step 1: metadata (JSON)
json_file = munich_folder / f"mendeley_dataset_{MENDELEY_ID}.json"
if not json_file.exists():
    try:
        response = requests.get(f"https://data.mendeley.com/public-api/datasets/{MENDELEY_ID}", headers=HEADERS, timeout=60)
        response.raise_for_status()
        json_file.write_text(response.text, encoding="utf-8")
    except requests.RequestException as error:
        failed.append(["Munich", f"Mendeley dataset {MENDELEY_ID}", str(error)])
if json_file.exists():
    record = json.loads(json_file.read_text(encoding="utf-8"))
    zenodo_info.append({"dataset": "Munich", "doi": record["doi"]["id"], "licence": record["data_licence"]["short_name"],
                        "title": record["name"][:60]})
    print(f"Mendeley: '{record['name']}' | version {record['version']} | files:",
          [(entry["filename"], entry["size"]) for entry in record["files"]])

# Step 2: the whole dataset as one ZIP file
munich_zip = munich_folder / f"mendeley_{MENDELEY_ID}_v{MENDELEY_VERSION}.zip"
url = f"https://data.mendeley.com/public-api/zip/{MENDELEY_ID}/download/{MENDELEY_VERSION}"
try:
    status = download_file(url, munich_zip)
    acquisition_log.append(["Munich", munich_zip.name, url, status])
except requests.RequestException as error:
    failed.append(["Munich", munich_zip.name, str(error)])

# Step 3: extract the two CSV files (the ZIP stores them inside a folder; only the file name is kept)
if munich_zip.exists():
    with zipfile.ZipFile(munich_zip) as archive:
        for member in archive.namelist():
            if member.endswith(".csv"):
                (RAW / "munich" / Path(member).name).write_bytes(archive.read(member))
                print("Extracted:", Path(member).name)

pd.DataFrame(zenodo_info)


# ### 3.1.5 Are all required files present?

# In[12]:


graz_folder = RAW / "graz" / "extracted" / "data" / "raw"
REQUIRED_FILES = [RAW / "uci" / "datatraining.txt", RAW / "uci" / "datatest.txt", RAW / "uci" / "datatest2.txt",
                  RAW / "aalborg" / "dataset__2023_02_27__2023_12_31.csv",
                  graz_folder / "Room_A" / "sensor_data.csv", graz_folder / "Room_B" / "sensor_data.csv",
                  RAW / "aalto" / "training_data_1.csv", RAW / "aalto" / "training_data_2.csv",
                  RAW / "aalto" / "ventilation_test.csv",
                  ashrae_folder / OU44_FILES[0], ashrae_folder / OU44_FILES[1],
                  RAW / "munich" / "office_A.csv", RAW / "munich" / "office_B.csv"]
for room in range(1, 6):
    REQUIRED_FILES.append(RAW / "robod" / f"combined_Room{room}.csv")

missing_files = [str(path) for path in REQUIRED_FILES if not path.exists()]
for row in failed:
    print("Could not reach:", row[1], "-", row[2][:80])
if len(missing_files) > 0:
    print("Missing:", missing_files)
    raise FileNotFoundError("Download the missing files (see README) or put occupancy_data_raw.zip in the data folder.")

log = pd.DataFrame(acquisition_log, columns=["dataset", "file", "source", "status"])
log.to_csv(TABLES / "31_acquisition_log.csv", index=False)
print("All", len(REQUIRED_FILES), "required files are present.")
log[["dataset", "file", "status"]]


# **Result**
# - All 18 required raw files are present.
# - Every download is logged in `results/part1/31_acquisition_log.csv`.
# - Each Zenodo file has exactly the size reported by the API, so no download is incomplete [Computed].
# - Licences recorded: CC BY 4.0 (UCI, Aalborg, Aalto, Munich) and AGPL-3.0 (Graz). ROBOD and the ASHRAE archive (OU44) publish no licence, so they are used for non-commercial coursework with citation.

# ## 3.2 Data Understanding
# 
# **Purpose:** learn the structure, data types, ranges and label distribution of each source **before** changing anything.
# - UCI is inspected in full detail (the Practice 1 sequence).
# - The other sources get the same checks in a shorter form.

# In[13]:


uci_train_raw = pd.read_csv(RAW / "uci" / "datatraining.txt")
uci_test_raw = pd.read_csv(RAW / "uci" / "datatest.txt")
uci_test2_raw = pd.read_csv(RAW / "uci" / "datatest2.txt")

robod_raw = {}
for room in range(1, 6):
    robod_raw[room] = pd.read_csv(RAW / "robod" / f"combined_Room{room}.csv")

aalborg_raw = pd.read_csv(RAW / "aalborg" / "dataset__2023_02_27__2023_12_31.csv", sep=";", low_memory=False)

graz_sensors_raw = {}
graz_labels_raw = {}
for room in ["A", "B"]:
    graz_sensors_raw[room] = pd.read_csv(graz_folder / f"Room_{room}" / "sensor_data.csv")
    label_file = list((graz_folder / f"Room_{room}").glob("image-based-occupancy-groundtruth.*"))[0]   # .CSV or .csv
    graz_labels_raw[room] = pd.read_csv(label_file, sep=";", encoding="utf-8-sig")

aalto_train1_raw = pd.read_csv(RAW / "aalto" / "training_data_1.csv")
aalto_train2_raw = pd.read_csv(RAW / "aalto" / "training_data_2.csv")
aalto_vent_raw = pd.read_csv(RAW / "aalto" / "ventilation_test.csv")

# The two added datasets
ou44_sensors_raw = pd.read_csv(ashrae_folder / OU44_FILES[0])
ou44_labels_raw = pd.read_csv(ashrae_folder / OU44_FILES[1])
munich_raw = {}
for office in ["A", "B"]:
    munich_raw[office] = pd.read_csv(RAW / "munich" / f"office_{office}.csv", index_col=0)   # first column = row number
print("All raw files loaded.")


# ### 3.2.1 UCI

# In[14]:


print("Shape (rows, columns):", uci_train_raw.shape)
display(uci_train_raw.head())
uci_train_raw.info()


# In[15]:


display(uci_train_raw.describe().round(2))
print("Target distribution (%):")
print((uci_train_raw["Occupancy"].value_counts(normalize=True) * 100).round(1))
print("\nMissing values per column:")
print(uci_train_raw.isna().sum())


# - `date` is stored as text, so it must be converted to a datetime. No time zone is given [Doc].
# - All sensors are numeric and complete.
# - The target is imbalanced: 21% of minutes are occupied.

# In[16]:


# The three UCI files: which period does each one cover?
uci_files = {"datatraining.txt": uci_train_raw, "datatest.txt": uci_test_raw, "datatest2.txt": uci_test2_raw}
uci_periods = []
for name, frame in uci_files.items():
    file_time = pd.to_datetime(frame["date"])
    uci_periods.append([name, len(frame), file_time.min(), file_time.max(), round(frame["Occupancy"].mean() * 100, 1)])
pd.DataFrame(uci_periods, columns=["file", "rows", "first time", "last time", "occupied (%)"]).sort_values("first time")


# - The file called **"test" is earlier in time than the "training" file** [Computed]. The published split is therefore not chronological.
# - Decision: the three files are combined and sorted by time (Section 3.3). Part II makes its own chronological split.

# ### 3.2.2 ROBOD, Aalborg, Graz, Aalto, OU44 and Munich

# In[17]:


robod_columns = ["timestamp", "air_temperature", "indoor_relative_humidity", "illuminance", "indoor_co2",
                 "baromatic_pressure", "occupant_presence"]
print("ROBOD Room 3:", robod_raw[3].shape)
display(robod_raw[3][robod_columns].head(3))
print("Target:", robod_raw[3]["occupant_presence"].value_counts().to_dict())


# In[18]:


aalborg_room_a = ["timestamp", "RoomA:Sensor__room_temperature", "RoomA:Light__level__ceiling",
                  "RoomA:Sensor__CO2", "RoomA:People__amount"]
print("Aalborg (all six rooms in one table):", aalborg_raw.shape)
display(aalborg_raw[aalborg_room_a].head(3))
print("Missing values in the Room A columns:")
print(aalborg_raw[aalborg_room_a].isna().sum())


# In[19]:


print("Graz Room A sensors:", graz_sensors_raw["A"].shape, "| labels:", graz_labels_raw["A"].shape)
display(graz_sensors_raw["A"][["Date", "temperature", "humidity", "light", "co2", "occupancy"]].head(3))
display(graz_labels_raw["A"].head(3))


# In[20]:


print("Aalto files:", aalto_train1_raw.shape, aalto_train2_raw.shape, aalto_vent_raw.shape)
display(aalto_train2_raw.head(3))
print("Occupant count:", aalto_train2_raw["Occupant count"].value_counts().sort_index().to_dict())


# In[21]:


# OU44 (ASHRAE study 04): sensors and labels are separate files, one row per room and minute
print("OU44 sensors:", ou44_sensors_raw.shape, "| labels:", ou44_labels_raw.shape,
      "| rooms:", sorted(ou44_sensors_raw["Room_ID"].unique()))
display(ou44_sensors_raw.head(3))
display(ou44_labels_raw.head(3))
print("Time stamp format, sensors:", ou44_sensors_raw["Date_Time"].iloc[0], "| labels:", ou44_labels_raw["Date_Time"].iloc[0])
print("People count:", ou44_labels_raw["Occupant_Number_Measurement"].describe().round(1).to_dict())
# The ASHRAE files mark a missing value with the code -999 [Doc]. Does it appear in OU44?
print("OU44: number of -999 values in all its columns:",
      int((ou44_sensors_raw == -999).sum().sum() + (ou44_labels_raw == -999).sum().sum()))


# In[22]:


# Munich: one file per office, one row per minute. There is NO date: only a running day number and a month name.
print("Munich Office A:", munich_raw["A"].shape, "| Office B:", munich_raw["B"].shape)
display(munich_raw["A"].head(3))
for office in ["A", "B"]:
    raw = munich_raw[office]
    rows_per_day = raw.groupby("DAY").size()
    print(f"Office {office}: days {raw['DAY'].min()}-{raw['DAY'].max()} ({raw['DAY'].nunique()} days), "
          f"rows per day: {rows_per_day.min()}-{rows_per_day.max()}, months in file order: {list(raw['MONTH'].unique())}")
    daily_occupied = raw.groupby("DAY")["OCCUPANCY"].mean()
    print(f"   label values: {raw['OCCUPANCY'].value_counts().to_dict()} | days without any occupied minute: {(daily_occupied == 0).sum()}")


# In[23]:


# Columns that look useful but must NOT become model inputs: what do they contain?
print("Graz Room A 'occupancy' column (infrared sensor, documented values 0-2):")
print(graz_sensors_raw["A"]["occupancy"].value_counts().sort_index().to_dict())
same_as_label = (aalto_train2_raw["Occupant count (ML estimate)"] == aalto_train2_raw["Occupant count"]).mean()
print("Aalto training_data_2: ML estimate equals the true count in", round(same_as_label * 100, 1), "% of minutes")
print("ROBOD Room 4 'wifi_connected_devices' (first values):", robod_raw[4]["wifi_connected_devices"].head(8).tolist())
munich_all = pd.concat([munich_raw["A"], munich_raw["B"]], ignore_index=True)
print("Munich: window open in", round(munich_all["WINDOW"].mean() * 100, 1), "% of minutes; sound level (dB) median when occupied:",
      munich_all.loc[munich_all["OCCUPANCY"] == 1, "SPL"].median(), "vs empty:", munich_all.loc[munich_all["OCCUPANCY"] == 0, "SPL"].median())


# ### 3.2.3 Source-specific differences
# 
# | Source | Layout | Time stamp | Label | Missing sensor |
# |---|---|---|---|---|
# | UCI | 3 long files | local, no zone | 0/1 | – |
# | ROBOD | 1 file per room, many extra columns | `+08:00` | 0/1 + count | – |
# | Aalborg | **one wide table**, a column group per room | ISO with offset | people count, many gaps | humidity |
# | Graz | sensors and labels in **separate files** | sensors UTC, labels local | people count | – |
# | Aalto | 3 long files | no zone, not documented | people count | light |
# | OU44 | sensors and labels in **separate files**, all rooms in one long table | UTC [Doc], **two different text formats** | people count | – |
# | Munich | 1 file per office | **no date**: running day number + month name + clock time | 0/1 | – |
# 
# - Graz's sensor column `occupancy` is an infrared sensor, **not** the ground truth. It also contains the codes 123 and 254, which are outside its documented range 0-2 [Doc, Computed].
# 
# **How "occupied" is defined in each dataset (label reliability)**
# 
# | Dataset | Original label | Produced by | Our target |
# |---|---|---|---|
# | UCI | 0/1 per minute | time-stamped photos [Doc] | as published |
# | ROBOD | presence 0/1 and count | camera-based [Doc] | presence (equals count > 0) |
# | Aalborg | people count | cameras with YOLOv5 detection [Doc] | 1 if count > 0; missing count stays missing |
# | Graz | people count | manually labelled images [Doc] | 1 if count > 0 |
# | Aalto | people count | camera counting (file 1), manual record (files 2-3) [Doc] | 1 if count > 0 |
# | OU44 | people count | stereo cameras counting people in and out at the doors [Doc] | 1 if count > 0 |
# | Munich | 0/1 per minute | the occupants pressed a button on their desk [Doc] | as published |
# 
# - These methods are **not equivalent**: a manual image label, an automatic camera count and a photo-based binary label can disagree about short visits. Occupancy **rates** are therefore not compared as if they were measured the same way; only **patterns** (direction and ranking of effects) are compared across datasets.
# - Aalto's room was renovated after March 2025 (insulation added) [Doc], so its three files are treated as separate campaigns.
# 
# **Columns excluded from the model inputs**
# 
# | Column | Dataset | Reason |
# |---|---|---|
# | `wifi_connected_devices` | ROBOD | counts phones and laptops: almost a direct occupancy signal and a privacy concern |
# | `occupancy` (IR sensor), `motion` (PIR), `ltrCnt` / `rtlCnt` (radar) | Graz | other occupancy detectors, not environmental sensors; radar has "no trustworthy ground truth" [Doc] |
# | `Occupant count (ML estimate)` | Aalto | the prediction of another model |
# | supply / extract airflow | Aalto | in the ventilation test, airflow was controlled by the occupant estimate [Doc] |
# | `Light__on_off_signal` | Aalborg | lighting control that follows people |
# | energy columns (lighting, plug, cooling) | ROBOD | building response to occupancy |
# | `WINDOW` (window contact) | Munich | opened by the occupants (an action of people, not a measurement of the air) |
# | `SPL` (sound level), `IAQ` (air-quality index) | Munich | not one of the four common sensors; sound picks up speech, a privacy concern; IAQ is a vendor index computed from gas readings |
# 
# - Some of these columns are kept in the table **only** for the descriptive energy analysis in Appendix C. None of them is in the feature list (checked in 3.4.7).
# 
# **Variable types (Lecture 1)**
# 
# | Variable | Type | Role |
# |---|---|---|
# | temperature, humidity, light, CO₂ | numerical, continuous | inputs |
# | occupancy | categorical, binary | **target** |
# | occupant count | numerical, discrete | source of the target, never an input |
# | room, room type, dataset | categorical, nominal | identifiers |
# | time | date-time | source of time features |

# **Interpretation**
# - The seven sources differ in layout, time format, label type and available sensors. Section 3.3 handles each difference explicitly.
# - Two sensors are **not measured** in some sources (Aalborg humidity, Aalto light). This is not missing data. OU44 and Munich have all four sensors.
# - The UCI "test" file (2-4 Feb) is earlier than the "training" file (4-10 Feb), so the files are combined and sorted [Computed].
# - Labels are imbalanced from the start: the UCI training file is 21% occupied [Computed].
# - Aalborg has many missing labels: 39,815 of 88,717 in Room A [Computed]. OU44 and Munich have a label for every row.
# - **OU44** writes the time in two formats (`2018-03-09 00:00` in the sensor file, `3/9/2018 0:00` in the label file), so each file is parsed with its own format. It uses no missing-value code -999 [Computed].
# - **Munich has no calendar dates.** Each office file is a sequence of complete days (1,440 minutes each), numbered 1-80 (Office A) and 1-20 (Office B), with only the month name; the months are not in calendar order across the year (Office A: September ... June) [Computed]. Every one of the 100 days contains occupied minutes, so they are most likely selected **working days** [Interpretation].
# - Several columns would give the answer away (Graz IR sensor with invalid codes 123 and 254, Aalto ML estimate that matches the true count in 45.9% of minutes, ROBOD Wi-Fi devices) [Computed]. They are never used as inputs. The Munich sound level is also much higher when occupied (median 37.7 vs 28.4 dB) and is left out for the reasons in the table.

# ## 3.3 Data Cleaning
# 
# Cleaning has two parts:
# - **3.3.1-3.3.4, inconsistent formats.** The seven sources use different time formats, time zones, column names, units and layouts. They are made consistent first, so that every later check works the same way for all datasets.
# - **3.3.5-3.3.10, errors in the values:** data types, duplicates, invalid values, data-entry errors and outliers.
# - **Missing values** are analysed in 3.4.2, after the data are on a regular time grid: only then can an unrecorded period be told apart from a missing measurement.
# 
# **Purpose:** turn the seven layouts into **one table** with the same column names, units and time meaning, so that one set of cleaning and analysis code can treat all 20 rooms.
# 
# | Standard column | Meaning | Unit |
# |---|---|---|
# | `dataset`, `room`, `room_type` | source, room id, room type | text |
# | `time_original` | timestamp exactly as in the raw file (for traceability) | text |
# | `time` | local clock time of the building | datetime |
# | `temperature`, `humidity`, `light`, `co2` | sensors | °C, %RH, lux, ppm |
# | `pressure_hpa` | air pressure (for the humidity ratio, 3.4.4) | hPa |
# | `occupancy`, `occupant_count` | target (0/1) and number of people | –, persons |
# | `lighting_energy`, `plug_energy`, `cooling_energy`, `light_switch_on`, `supply_airflow` | building signals, used only in the supplementary analysis | kWh, 0/1, l/s |

# ### 3.3.1 Inconsistent formats: timestamps
# 
# | Dataset | In the file | Documentation | Treatment |
# |---|---|---|---|
# | UCI | `2015-02-04 17:51:00` | not stated | kept; **[Assumption]** Belgian local time |
# | ROBOD | `2021-09-07 00:05 +08:00` | Singapore time [Doc] | `+08:00` text removed → local time; indoor sensors checked in 3.3.2 |
# | Aalborg | `2023-02-27T00:05:00+0100` | ISO 8601 with offset [Doc] | converted to Copenhagen local time; UTC kept in `time_utc` |
# | Graz sensors | `2023-09-12 09:05:00+00:00` | UTC [Doc] | converted to Vienna local time; UTC kept in `time_utc` |
# | Graz labels | `2023-09-12 11:05` | local time of the images | converted to UTC, then joined to the sensors on `time_utc` |
# | Aalto | `2024-02-28 10:25:00` | not stated | **kept as published**; time zone unknown (limitation) |
# | OU44 sensors / labels | `2018-03-09 00:00` / `3/9/2018 0:00` | UTC [Doc] | both parsed with an explicit format, joined on UTC, converted to Copenhagen local time; UTC kept in `time_utc` |
# | Munich | `DAY 1`, `0:00:00`, `September` | no date published | **placeholder date** (day 1 = 1 Jan 2000, day 2 = 2 Jan 2000, ...) + the real clock time; weekday unknown |
# 
# - **Local time** is used for analysis because occupancy follows the local working day.
# - **Clock changes.** On 29 October 2023, Denmark and Austria turned their clocks back: local 02:00-02:59 happened **twice**. Two readings with the same local time are then two real measurements, one hour apart. To keep both, Aalborg and Graz also keep their **UTC time** (`time_utc`), which never repeats. OU44 keeps its UTC time for the same reason. UCI (February), ROBOD (Singapore has no clock change), Aalto (no recordings at night) and Munich (no dates) are not affected.
# - Graz labels have no time zone and contain the repeated hour only **once** (12 label rows fewer than sensor rows in Room A) [Computed]. A label at 02:30 that night could belong to either reading, so these labels are not used (`ambiguous="NaT"`).
# - Aalto's first and last occupied hours (05:00 and 17:00 as published) suggest UTC. This is not documented, so no conversion is made, and Aalto hour-of-day results are treated as uncertain.
# - **Munich's placeholder dates** keep the order of the days and the real clock time, so hour-of-day is correct, but weekdays, seasons and calendar plots are **not** real. Its days are treated as working days [Assumption] (3.4.5).

# ### 3.3.2 Checking the ROBOD clock (with a sensitivity check)
# - In ROBOD, indoor light was highest at night. Two independent signals in the same files can test the clock:
#   - outdoor solar radiation (weather station)
#   - the occupancy label

# In[24]:


robod_check = pd.concat([robod_raw[1], robod_raw[2], robod_raw[3], robod_raw[4], robod_raw[5]], ignore_index=True)
robod_check["time"] = pd.to_datetime(robod_check["timestamp"].str.replace(" +08:00", "", regex=False))
robod_check["hour"] = robod_check["time"].dt.hour

by_hour = robod_check.groupby("hour")[["global_horizontal_solar_radiation", "illuminance",
                                       "lighting_energy", "occupant_presence"]].mean()
print("Hour with the highest average value (timestamps as published):")
print(by_hour.idxmax())


# In[25]:


shifted_hour = (robod_check["time"] + pd.Timedelta(hours=8)).dt.hour
light_if_shifted = robod_check.groupby(shifted_hour)["illuminance"].mean()

fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
axes[0].plot(by_hour.index, by_hour["global_horizontal_solar_radiation"], color="#f2a600", marker="o")
axes[0].set_title("Outdoor solar radiation (weather station)")
axes[0].set_ylabel("W/m²")
axes[1].plot(by_hour.index, by_hour["illuminance"], color="#f47230", marker="o")
axes[1].set_title("Indoor light, timestamps as published")
axes[1].set_ylabel("Light (lux)")
axes[2].plot(light_if_shifted.index, light_if_shifted.values, color="#257de0", marker="o")
axes[2].set_title("Indoor light, if moved +8 h")
axes[2].set_ylabel("Light (lux)")
for ax in axes:
    ax.set_xlabel("Hour of day")
    ax.grid(alpha=0.3)
plt.tight_layout()
save_figure("33_robod_clock_check")
plt.show()


# In[26]:


# Sensitivity check: the same simple results with the published clock (shift 0) and with the +8 h shift
INDOOR_SENSORS = {"illuminance": "light", "indoor_co2": "co2", "air_temperature": "temperature",
                  "indoor_relative_humidity": "humidity"}
sensitivity = []
for room in range(1, 6):
    room_df = robod_raw[room].copy()
    room_df["time"] = pd.to_datetime(room_df["timestamp"].str.replace(" +08:00", "", regex=False))
    labels = room_df[["time", "occupant_presence"]]
    for shift in [0, 8]:
        sensors = room_df[["time"] + list(INDOOR_SENSORS)].copy()
        sensors["time"] = sensors["time"] + pd.Timedelta(hours=shift)
        joined = labels.merge(sensors, on="time")
        for column, name in INDOOR_SENSORS.items():
            occupied = joined.loc[joined["occupant_presence"] == 1, column].median()
            empty = joined.loc[joined["occupant_presence"] == 0, column].median()
            sensitivity.append({"room": f"Room{room}", "shift (h)": shift, "sensor": name,
                                "Spearman with occupancy": joined[column].corr(joined["occupant_presence"], method="spearman"),
                                "median occupied - empty": occupied - empty})
sensitivity = pd.DataFrame(sensitivity)
sensitivity.to_csv(TABLES / "33_robod_clock_sensitivity.csv", index=False)

# Spearman correlation with occupancy: one row per sensor and clock, one column per room
sensitivity.pivot_table(index=["sensor", "shift (h)"], columns="room", values="Spearman with occupancy").round(2)


# **Evidence and decision**
# - Documentation: all ROBOD timestamps are Singapore time [Doc].
# - What the data show [Computed]:
#   - With the published timestamps, solar radiation peaks at 13:00, lighting energy at 16:00 and occupancy at 14:00, but indoor light peaks at 08:00.
#   - With the published timestamps, indoor light is **negatively** related to occupancy in every room (rooms would be darker when people are present). After a +8 h shift, it is positive in every room.
# - 8 h is exactly the offset between Singapore time and UTC, so the indoor sensor unit was **probably** logged in UTC.
# - **What depends on the clock** (sensitivity table above):
#   - CO₂ is positively related to occupancy with **both** clocks.
#   - Light is negative with the published clock and positive with +8 h.
#   - Temperature and humidity are mostly **positive** with the published clock and mostly **negative** with +8 h.
#   - So every ROBOD statement about light, temperature and humidity is conditional on this choice; the CO₂ statement is not.
# - **What this does not prove.** Agreement with daylight and with the labels makes the shift likely, but it cannot prove how the logger stored time. Only the dataset authors could confirm it.
# - **Decision [Assumption]:** the main analysis uses the shifted indoor sensors (`ROBOD_SHIFT_HOURS = 8`). Labels, energy and weather columns are not changed.
# - **Both versions are kept:** the table above gives the main ROBOD results for both clocks, the findings in 3.6 say which ROBOD results depend on the choice, and Part II repeats the ROBOD models with the published clock (`ROBOD_SHIFT_HOURS = 0`).

# ### 3.3.3 Inconsistent column names and units: one block per dataset
# - Each block renames columns, converts the time, and adds `dataset`, `room` and `room_type`.
# - A sensor that a source does not have stays `NaN`: **not measured**, which is different from missing.
# - Labels: when a source gives a people count, `occupancy = 1` if the count is above 0. A missing count stays missing.

# In[27]:


# UCI: stack the three published files (they cover different days), then rename
uci = pd.concat([uci_train_raw, uci_test_raw, uci_test2_raw], ignore_index=True)
uci = uci.rename(columns={"Temperature": "temperature", "Humidity": "humidity", "Light": "light",
                          "CO2": "co2", "Occupancy": "occupancy"})
uci["time_original"] = uci["date"]
uci["time"] = pd.to_datetime(uci["date"])
uci["dataset"] = "UCI"
uci["room"] = "UCI-Office"
uci["room_type"] = "office"
uci["pressure_hpa"] = 1013.25          # no pressure sensor: standard sea-level pressure (checked in 3.4.4)
print("UCI rows:", len(uci))


# In[28]:


# ROBOD: move the indoor sensors (3.3.2), then join them back with labels and energy on the corrected time
ROBOD_SHIFT_HOURS = 8
ROBOD_ROOM_TYPE = {1: "lecture room", 2: "lecture room", 3: "office", 4: "office", 5: "library"}
INDOOR = ["air_temperature", "indoor_relative_humidity", "illuminance", "indoor_co2"]

robod_rooms = []
for room in range(1, 6):
    room_df = robod_raw[room].copy()
    room_df["time"] = pd.to_datetime(room_df["timestamp"].str.replace(" +08:00", "", regex=False))

    indoor = room_df[["time"] + INDOOR].copy()
    indoor["time"] = indoor["time"] + pd.Timedelta(hours=ROBOD_SHIFT_HOURS)
    other = room_df.drop(columns=INDOOR)
    room_df = other.merge(indoor, on="time", how="inner")       # keep times that have both labels and sensors

    room_df["room"] = f"ROBOD-Room{room}"
    room_df["room_type"] = ROBOD_ROOM_TYPE[room]
    robod_rooms.append(room_df)

robod = pd.concat(robod_rooms, ignore_index=True)
robod = robod.rename(columns={"air_temperature": "temperature", "indoor_relative_humidity": "humidity",
                              "illuminance": "light", "indoor_co2": "co2", "baromatic_pressure": "pressure_hpa",
                              "occupant_presence": "occupancy", "plug_load_energy": "plug_energy",
                              "chilled_water_energy": "cooling_energy"})
robod["time_original"] = robod["timestamp"]
robod["dataset"] = "ROBOD"
print("ROBOD rows as published:", sum(len(robod_raw[r]) for r in range(1, 6)), "| after the clock alignment:", len(robod))


# In[29]:


# Aalborg: wide table (one column group per room) -> long table (one row per room and time)
time_utc = pd.to_datetime(aalborg_raw["timestamp"], utc=True)                   # reads the +0100 / +0200 offsets
aalborg_local_time = time_utc.dt.tz_convert("Europe/Copenhagen").dt.tz_localize(None)
aalborg_utc_time = time_utc.dt.tz_localize(None)                                 # UTC, without the zone label

aalborg_rooms = []
for room in ["A", "B", "C", "D", "E", "F"]:
    room_df = pd.DataFrame()
    room_df["time_original"] = aalborg_raw["timestamp"]
    room_df["time"] = aalborg_local_time
    room_df["time_utc"] = aalborg_utc_time
    room_df["temperature"] = aalborg_raw[f"Room{room}:Sensor__room_temperature"]
    room_df["light"] = aalborg_raw[f"Room{room}:Light__level__ceiling"]
    room_df["co2"] = aalborg_raw[f"Room{room}:Sensor__CO2"]
    room_df["occupant_count"] = aalborg_raw[f"Room{room}:People__amount"]
    room_df["light_switch_on"] = aalborg_raw[f"Room{room}:Light__on_off_signal"]
    room_df["room"] = f"Aalborg-{room}"
    aalborg_rooms.append(room_df)

aalborg = pd.concat(aalborg_rooms, ignore_index=True)
# occupancy = 1 if at least one person; a missing count stays missing (np.where would turn NaN into 0)
aalborg["occupancy"] = np.where(aalborg["occupant_count"] > 0, 1.0, 0.0)
aalborg.loc[aalborg["occupant_count"].isna(), "occupancy"] = np.nan
aalborg["dataset"] = "Aalborg"
aalborg["room_type"] = "office"
print("Aalborg rows:", len(aalborg), "| rows without a timestamp:", aalborg["time"].isna().sum())


# In[30]:


# Graz: sensor time is UTC; labels are local time -> both get a UTC column, and they are joined on it
graz_rooms = []
for room in ["A", "B"]:
    sensors = graz_sensors_raw[room].copy()
    sensors["time_original"] = sensors["Date"]
    sensors["time_utc"] = pd.to_datetime(sensors["Date"], utc=True).dt.tz_localize(None)
    sensors["time"] = pd.to_datetime(sensors["Date"], utc=True).dt.tz_convert("Europe/Vienna").dt.tz_localize(None)
    sensors = sensors.rename(columns={"occupancy": "ir_sensor"})     # infrared sensor (Room A only), NOT the label

    labels = graz_labels_raw[room].copy()
    local_label_time = pd.to_datetime(labels["Date"]).dt.tz_localize("Europe/Vienna", ambiguous="NaT")
    labels["time_utc"] = local_label_time.dt.tz_convert("UTC").dt.tz_localize(None)
    print(f"Graz {room}: labels in the repeated clock-change hour (not usable):", labels["time_utc"].isna().sum())
    labels = labels.dropna(subset=["time_utc"])
    labels = labels.rename(columns={"Image-based-occupancy": "occupant_count"})

    room_df = sensors.merge(labels[["time_utc", "occupant_count"]], on="time_utc", how="left")
    room_df["room"] = f"Graz-{room}"
    graz_rooms.append(room_df)

graz = pd.concat(graz_rooms, ignore_index=True)
graz["occupancy"] = np.where(graz["occupant_count"] > 0, 1.0, 0.0)
graz.loc[graz["occupant_count"].isna(), "occupancy"] = np.nan
graz["dataset"] = "Graz"
graz["room_type"] = "office"
graz["pressure_hpa"] = 1013.25 * (1 - 2.25577e-5 * 353) ** 5.25588    # [Assumption] standard atmosphere at 353 m
print("Graz rows:", len(graz), f"| sensor rows with a label: {graz['occupancy'].notna().mean() * 100:.2f}%")
print("Assumed Graz air pressure:", round(graz["pressure_hpa"].iloc[0], 1), "hPa")


# In[31]:


# Aalto: stack the three files; time kept as published (time zone not documented)
aalto = pd.concat([aalto_train1_raw, aalto_train2_raw, aalto_vent_raw], ignore_index=True)
aalto = aalto.rename(columns={"Temperature (°C)": "temperature", "Relative Humidity (%)": "humidity",
                              "Room CO2 (ppm)": "co2", "Pressure (mbar)": "pressure_hpa",
                              "Supply airflow (l/s)": "supply_airflow", "Occupant count": "occupant_count"})
aalto["time_original"] = aalto["time"]
aalto["time"] = pd.to_datetime(aalto["time"])
aalto["occupancy"] = np.where(aalto["occupant_count"] > 0, 1, 0)
aalto["dataset"] = "Aalto"
aalto["room"] = "Aalto-Lab"
aalto["room_type"] = "lab office"
occupied_hours = aalto.loc[aalto["occupancy"] == 1, "time"].dt.hour
print("Aalto rows:", len(aalto), "| first and last occupied hour (as published):", occupied_hours.min(), "-", occupied_hours.max())


# In[32]:


# OU44 (ASHRAE study 04): sensors and labels are joined on the same minute and room.
# The two files write the time differently ("2018-03-09 00:00" and "3/9/2018 0:00"), so both are parsed with their own format.
# The OU44 documentation says the time is UTC [Doc] -> converted to Copenhagen local time; UTC is kept in time_utc.
sensors = ou44_sensors_raw.copy()
sensors["time_utc"] = pd.to_datetime(sensors["Date_Time"], format="%Y-%m-%d %H:%M")
labels = ou44_labels_raw.copy()
labels["time_utc"] = pd.to_datetime(labels["Date_Time"], format="%m/%d/%Y %H:%M")
ou44 = sensors.merge(labels[["time_utc", "Room_ID", "Occupant_Number_Measurement"]], on=["time_utc", "Room_ID"], how="left")
ou44 = ou44.rename(columns={"Indoor_Temp[C]": "temperature", "Indoor_RH[%]": "humidity", "Indoor_CO2[ppm]": "co2",
                            "Indoor_Illuminance[LUX]": "light", "Occupant_Number_Measurement": "occupant_count"})
ou44["time_original"] = ou44["Date_Time"]
ou44["time"] = ou44["time_utc"].dt.tz_localize("UTC").dt.tz_convert("Europe/Copenhagen").dt.tz_localize(None)
ou44["occupancy"] = np.where(ou44["occupant_count"] > 0, 1.0, 0.0)
ou44.loc[ou44["occupant_count"].isna(), "occupancy"] = np.nan
ou44["dataset"] = "OU44"
ou44["room"] = "OU44-Room" + ou44["Room_ID"].astype(str)
ou44["room_type"] = ou44["Room_ID"].map({1: "lecture room", 2: "study zone", 3: "study zone"})    # roominfo.txt [Doc]
ou44["pressure_hpa"] = 1013.25            # [Assumption] Odense is near sea level; no pressure sensor
print("OU44 rows:", len(ou44), f"| rows with a label: {ou44['occupancy'].notna().mean() * 100:.1f}%")


# In[33]:


# Munich: no calendar date is published, only a running day number (DAY 1, 2, 3 ...) and the month name.
# The day number becomes a PLACEHOLDER date: day 1 = 1 January 2000, day 2 = 2 January 2000, ... (NOT the real date).
# The clock time of every minute is real, so the hour of day is correct. The weekday is unknown (handled in 3.4.5).
MUNICH_DAY_ONE = pd.Timestamp("2000-01-01")
munich_rooms = []
for office in ["A", "B"]:
    raw = munich_raw[office]
    room_df = pd.DataFrame()
    room_df["time_original"] = raw["MONTH"] + ", day " + raw["DAY"].astype(str) + ", " + raw["TIME"]
    room_df["time"] = MUNICH_DAY_ONE + pd.to_timedelta(raw["DAY"] - 1, unit="D") + pd.to_timedelta(raw["TIME"])
    room_df["temperature"] = raw["Tin"]
    room_df["humidity"] = raw["RH"]
    room_df["light"] = raw["Ev"]                                   # illuminance (lux) at desk level
    room_df["co2"] = raw["CO2"]
    room_df["occupancy"] = raw["OCCUPANCY"]                        # 0/1, entered by the occupants [Doc]
    room_df["room"] = f"Munich-Office{office}"
    munich_rooms.append(room_df)

munich = pd.concat(munich_rooms, ignore_index=True)
munich["dataset"] = "Munich"
munich["room_type"] = "office (2 people)"
munich["pressure_hpa"] = 1013.25 * (1 - 2.25577e-5 * 519) ** 5.25588    # [Assumption] standard atmosphere at 519 m (Munich)
print("Munich rows:", len(munich), "| placeholder dates:", munich["time"].min().date(), "to", munich["time"].max().date())
print("Sound level, IAQ index and window contact are not kept (3.2.3).")


# ### 3.3.4 The integrated table

# In[34]:


COLUMNS = ["dataset", "room", "room_type", "time_original", "time", "time_utc", "temperature", "humidity", "light", "co2",
           "pressure_hpa", "occupancy", "occupant_count",
           "lighting_energy", "plug_energy", "cooling_energy", "light_switch_on", "supply_airflow"]

data = pd.concat([uci, robod, aalborg, graz, aalto, ou44, munich], ignore_index=True)
data = data[COLUMNS]

# time_key: UTC where the source provides it (Aalborg, Graz), otherwise local time. It is unique within each room.
data["time_key"] = data["time_utc"].fillna(data["time"])
print("Combined table:", data.shape)
data.groupby("dataset").agg(rooms=("room", "nunique"), rows=("room", "size")).loc[DATASETS]


# In[35]:


data_dictionary = pd.DataFrame([
    ["UCI", "date", "time", "no zone", "parsed; [Assumption] Belgian local time"],
    ["UCI", "Temperature / Humidity / Light / CO2", "temperature / humidity / light / co2", "°C, %RH, lux, ppm", "renamed"],
    ["UCI", "Occupancy", "occupancy", "0/1", "renamed"],
    ["ROBOD", "timestamp", "time", "+08:00", "suffix removed; indoor sensors +8 h (3.3.2)"],
    ["ROBOD", "air_temperature / indoor_relative_humidity / illuminance / indoor_co2", "temperature / humidity / light / co2", "°C, %RH, lux, ppm", "renamed"],
    ["ROBOD", "baromatic_pressure", "pressure_hpa", "hPa", "renamed"],
    ["ROBOD", "occupant_presence / occupant_count", "occupancy / occupant_count", "0/1, persons", "renamed"],
    ["ROBOD", "lighting_energy / plug_load_energy / chilled_water_energy", "lighting / plug / cooling_energy", "kWh per 5 min", "renamed; EDA only"],
    ["Aalborg", "timestamp", "time", "ISO 8601 with offset", "converted to Copenhagen local time"],
    ["Aalborg", "Room?:Sensor__room_temperature / Light__level__ceiling / Sensor__CO2", "temperature / light / co2", "°C, lux, ppm", "wide -> long; humidity not measured"],
    ["Aalborg", "Room?:People__amount", "occupant_count, occupancy", "persons", "occupancy = 1 if count > 0; missing kept"],
    ["Aalborg", "Room?:Light__on_off_signal", "light_switch_on", "0/1", "EDA only"],
    ["Graz", "Date (sensors)", "time", "UTC", "converted to Vienna local time"],
    ["Graz", "Image-based-occupancy", "occupant_count, occupancy", "persons", "local time -> UTC, joined on time_utc; occupancy = 1 if count > 0"],
    ["Aalto", "time", "time", "no zone", "kept as published (time zone unknown)"],
    ["Aalto", "Temperature / Relative Humidity / Room CO2 / Pressure", "temperature / humidity / co2 / pressure_hpa", "°C, %RH, ppm, mbar = hPa", "renamed; light not measured"],
    ["Aalto", "Occupant count", "occupant_count, occupancy", "persons", "occupancy = 1 if count > 0"],
    ["Aalto", "Supply airflow (l/s)", "supply_airflow", "l/s", "EDA only"],
    ["OU44", "Date_Time (two formats)", "time", "UTC [Doc]", "parsed per file; converted to Copenhagen local time"],
    ["OU44", "Indoor_Temp / Indoor_RH / Indoor_Illuminance / Indoor_CO2", "temperature / humidity / light / co2", "°C, %RH, lux, ppm", "renamed"],
    ["OU44", "Occupant_Number_Measurement", "occupant_count, occupancy", "persons", "occupancy = 1 if count > 0"],
    ["Munich", "DAY + TIME (+ MONTH)", "time", "day number, no date", "placeholder date (day 1 = 2000-01-01) + real clock time"],
    ["Munich", "Tin / RH / Ev / CO2", "temperature / humidity / light / co2", "°C, %RH, lux, ppm", "renamed"],
    ["Munich", "OCCUPANCY", "occupancy", "0/1", "renamed (entered by the occupants)"],
], columns=["Dataset", "Original column", "Standard column", "Original unit / format", "Transformation"])
data_dictionary.to_csv(TABLES / "33_data_dictionary.csv", index=False)
data_dictionary


# **Result**
# - One table with **986,765 rows × 19 columns**, covering 7 sources and 20 rooms [Computed].
# - ROBOD: 52,128 → 47,520 rows. After the +8 h shift, 8 hours at the edge of each recording block have labels but no sensor readings [Computed].
# - Graz: 99.94% of sensor rows found a label when joined on UTC time. The only rows without a label are the 24 readings of the repeated clock-change hour in Room A, whose 12 labels cannot be assigned [Computed].
# - OU44: 190,080 minute rows (3 rooms), every one with a label after the join on UTC time and room. Munich: 144,000 minute rows (115,200 Office A + 28,800 Office B) [Computed].

# **Errors in the values (3.3.5-3.3.10).** Find and treat errors (wrong types, duplicated times, impossible values, frozen sensors) without deleting real behaviour.
# - An invalid **value** becomes `NaN`, and the row is kept, because its other sensors and its label are still valid.
# - Raw files are never changed.

# In[36]:


cleaning_log = []          # one entry per cleaning action
rows_before_cleaning = len(data)
print("Rows before cleaning:", rows_before_cleaning)


# ### 3.3.5 Incorrect data types, empty rows and categorical values

# In[37]:


print(data.dtypes)
no_time = data["time"].isna()
print("\nRows without a timestamp:", data.loc[no_time, "dataset"].value_counts().to_dict())


# In[38]:


# Treatment 1: rows without a timestamp cannot be used -> remove them
for dataset_name, count in data.loc[no_time, "dataset"].value_counts().items():
    cleaning_log.append({"dataset": dataset_name, "step": "3.3.5 types", "problem": "empty rows at the end of the file (no timestamp)",
                         "treatment": "rows removed", "values affected": count})
data = data[~no_time].copy()

# Treatment 2: make sure all measurement columns are numeric (text would become NaN)
numeric_columns = SENSORS + ["pressure_hpa", "occupancy", "occupant_count", "lighting_energy", "plug_energy",
                             "cooling_energy", "light_switch_on", "supply_airflow"]
missing_before = data[numeric_columns].isna().sum().sum()
for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")
missing_after = data[numeric_columns].isna().sum().sum()
print("Text values that could not be converted to numbers:", missing_after - missing_before)
print("Rows now:", len(data))


# - The 72 rows without a timestamp are blank lines at the end of the Aalborg file (12 lines × 6 rooms).
# - No sensor value was stored as text.

# In[39]:


# Inconsistent categorical values? Check the label values and the text columns
print("Label values per dataset:", data.groupby("dataset")["occupancy"].unique().to_dict())
print("Room names:", sorted(data["room"].unique()))
print("Room types:", sorted(data["room_type"].unique()))


# - Labels contain only 0, 1 or missing, and every room name and type is spelled one way. No categorical value needs correction.

# ### 3.3.6 Duplicate records
# - A duplicate is two rows for the **same room at the same moment**.
# - First check: same room and same **local** time.

# In[40]:


exact_duplicates = data.duplicated(subset=COLUMNS[1:]).sum()
same_local_time = data.duplicated(subset=["room", "time"], keep=False)
print("Exact duplicate rows (all columns equal):", exact_duplicates)
print("Rows sharing room + local time, per dataset:", same_local_time.groupby(data["dataset"]).sum().to_dict())
data.loc[same_local_time, ["room", "time_original", "time", "time_utc", "co2"]].head(4)


# - All rows that share a local time are on 29 October 2023 at 02:00-02:59, the hour that happened twice when clocks went back (see 3.3.1).
# - Their `time_original` and `time_utc` differ by one hour: they are **two real measurements**, not copies.
# - Second check: same room and same **`time_key`** (UTC for Aalborg and Graz).

# In[41]:


true_duplicates = data.duplicated(subset=["room", "time_key"]).sum()
print("Rows sharing room + time_key (true duplicates):", true_duplicates)
data = data.sort_values(["room", "time_key"]).reset_index(drop=True)


# - **Decision:** there are no true duplicates, so **no row is removed**. Later steps use `time_key` for ordering and the 5-minute grid, and `time` (local) only for hour-of-day features and plots.

# ### 3.3.7 Invalid values
# 
# | Sensor | Valid range | Reason |
# |---|---|---|
# | temperature | 0 to 50 °C | indoor offices; equals the Aalborg sensor range [Doc] |
# | humidity | 0 to 100 %RH | definition of relative humidity |
# | light | 0 to 100,000 lux | cannot be negative; about full sunlight |
# | CO₂ | 300 to 5,000 ppm (Aalborg: up to 2,000 [Doc]) | outdoor air is about 420 ppm, so below 300 is not possible indoors [Assumption] |

# In[42]:


VALID_RANGES = {"temperature": (0, 50), "humidity": (0, 100), "light": (0, 100000), "co2": (300, 5000)}

invalid_counts = {}
for sensor in SENSORS:
    low = VALID_RANGES[sensor][0]
    high = VALID_RANGES[sensor][1]
    is_invalid = (data[sensor] < low) | (data[sensor] > high)
    if sensor == "co2":
        is_invalid = is_invalid | ((data["dataset"] == "Aalborg") & (data["co2"] > 2000))   # documented Aalborg range
    invalid_counts[sensor] = is_invalid.groupby(data["dataset"]).sum()
    if is_invalid.sum() > 0:
        print(sensor, "invalid values:", data.loc[is_invalid, sensor].tolist())
    data.loc[is_invalid, sensor] = np.nan

invalid_counts = pd.DataFrame(invalid_counts).loc[DATASETS]
for dataset_name in DATASETS:
    count = invalid_counts.loc[dataset_name].sum()
    if count > 0:
        cleaning_log.append({"dataset": dataset_name, "step": "3.3.7 invalid values", "problem": "value outside the valid range",
                             "treatment": "value set to NaN", "values affected": count})
invalid_counts


# ### 3.3.8 Data-entry errors: frozen sensor periods
# - Real air always changes a little in at least one sensor. If **no** sensor changes for a whole 6-hour block (with at least 30 readings), the logger repeated its last value instead of measuring.

# In[43]:


data["block_6h"] = data["time"].dt.floor("6h")
distinct_values = data.groupby(["room", "block_6h"])[SENSORS].nunique()
readings = data.groupby(["room", "block_6h"])["temperature"].count()
is_stuck = (distinct_values.max(axis=1) <= 1) & (readings >= 30)

stuck_blocks = is_stuck[is_stuck].index
print("Stuck 6-hour blocks:", len(stuck_blocks))
pd.DataFrame(list(stuck_blocks), columns=["room", "block start"])


# In[44]:


# Treatment: the sensor values in stuck blocks are not real measurements -> NaN. Labels are kept.
in_stuck_block = data.set_index(["room", "block_6h"]).index.isin(stuck_blocks)
for dataset_name, count in data.loc[in_stuck_block, "dataset"].value_counts().items():
    cleaning_log.append({"dataset": dataset_name, "step": "3.3.8 frozen sensor", "problem": "no sensor changed for 6 hours",
                         "treatment": "sensor values set to NaN, labels kept", "values affected": count})
data.loc[in_stuck_block, SENSORS] = np.nan
data = data.drop(columns="block_6h")
print("Readings set to NaN:", in_stuck_block.sum())


# - Graz is affected most: about two days in early December 2023 in both rooms, and one night in November in Room A. Light even stays at a daytime level overnight.
# - OU44-Room1 has two short frozen blocks (12 July 2018 and the last recorded night, 22 February 2019; 180 readings) [Computed].
# - The sensor values are removed and the labels are kept.

# ### 3.3.9 Outliers (IQR rule)
# - A value is an outlier if it is below `Q1 − 1.5·IQR` or above `Q3 + 1.5·IQR`, computed per dataset.
# - The question is whether outliers are **errors** or the **occupancy signal** itself.

# In[45]:


uci_co2 = data.loc[data["dataset"] == "UCI", "co2"]

Q1 = uci_co2.quantile(0.25)
Q3 = uci_co2.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
print("Q1:", round(Q1, 1), "| Q3:", round(Q3, 1), "| IQR:", round(IQR, 1))
print("Lower bound:", round(lower_bound, 1), "| Upper bound:", round(upper_bound, 1))

uci_rows = data[data["dataset"] == "UCI"]
co2_outliers = uci_rows[(uci_rows["co2"] < lower_bound) | (uci_rows["co2"] > upper_bound)]
print("Number of CO2 outliers:", len(co2_outliers), f"({len(co2_outliers) / len(uci_rows) * 100:.1f}% of UCI rows)")
print("Occupied share among the outliers:", round(co2_outliers["occupancy"].mean() * 100, 1), "%")
print("Occupied share in all UCI rows:", round(uci_rows["occupancy"].mean() * 100, 1), "%")
co2_outliers[["time", "co2", "light", "occupancy"]].head()


# In[46]:


# The same rule for every dataset and sensor
q1 = data.groupby("dataset")[SENSORS].quantile(0.25)
q3 = data.groupby("dataset")[SENSORS].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outlier_pct = {}
occupied_among_outliers = {}
for sensor in SENSORS:
    row_lower = data["dataset"].map(lower[sensor])         # the bound of each row's own dataset
    row_upper = data["dataset"].map(upper[sensor])
    is_outlier = (data[sensor] < row_lower) | (data[sensor] > row_upper)
    outlier_pct[sensor] = is_outlier.groupby(data["dataset"]).mean() * 100
    occupied_among_outliers[sensor] = data.loc[is_outlier, "occupancy"].groupby(data.loc[is_outlier, "dataset"]).mean() * 100

outlier_summary = pd.concat({"outliers (%)": pd.DataFrame(outlier_pct),
                             "occupied among outliers (%)": pd.DataFrame(occupied_among_outliers)}, axis=1).loc[DATASETS].round(1)
outlier_summary[("occupied overall (%)", "")] = (
    data.groupby("dataset")["occupancy"].mean() * 100
).loc[DATASETS].round(1)
outlier_summary.to_csv(TABLES / "33_outliers_iqr.csv")
outlier_summary


# In[47]:


fig, axes = plt.subplots(1, 4, figsize=(17, 4))
titles = {"temperature": "Temperature (°C)", "humidity": "Relative humidity (%)", "light": "Light (lux)", "co2": "CO₂ (ppm)"}
for ax, sensor in zip(axes, SENSORS):
    boxes = []
    names = []
    for dataset_name in DATASETS:
        values = data.loc[data["dataset"] == dataset_name, sensor].dropna()
        if len(values) > 0:                                  # skip sensors that are not measured
            boxes.append(values)
            names.append(dataset_name)
    ax.boxplot(boxes, flierprops={"markersize": 1, "alpha": 0.3})
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=30)
    ax.set_title(titles[sensor])
    ax.grid(axis="y", alpha=0.3)
axes[2].set_yscale("symlog", linthresh=10)                  # light spans 0 to thousands of lux
axes[2].set_ylim(bottom=0)
plt.suptitle("Box plots per dataset (points = IQR outliers)", y=1.02)
plt.tight_layout()
save_figure("33_boxplots_by_dataset")
plt.show()


# **Decision: outliers are kept.**
# - Light and CO₂ outliers occur far more often while rooms are occupied than the overall occupied share. They are the signal, not errors.
# - ROBOD's temperature outliers reflect its tropical, air-conditioned building.
# - Impossible values were already removed in 3.3.7. The skew of light is handled with a log transform in 3.4.5.

# ### 3.3.10 Cleaning summary

# In[48]:


cleaning_table = pd.DataFrame(cleaning_log)
cleaning_table.to_csv(TABLES / "33_cleaning_summary.csv", index=False)
print("Rows before:", rows_before_cleaning, "| after:", len(data), "| removed:", rows_before_cleaning - len(data))
cleaning_table


# **Result and interpretation**
# - Rows: 986,765 → 986,693. Only the 72 blank rows were removed [Computed].
# - The 168 rows that share a local time with another row (Aalborg 144, Graz 24) are **kept**: they are real readings from the hour that occurred twice, and `time_utc` tells them apart [Computed].
# - Values set to `NaN`: 6 impossible values (Aalborg 4, Aalto 1, Munich 1) and 1,260 frozen readings (Graz 1,080, OU44 180) [Computed].
# - Outliers are frequent (up to about 10% of a sensor's values) and they belong to occupied periods. For example:
#   - UCI light outliers: 98% occupied, against 23% overall.
#   - Graz CO₂ outliers: 88% occupied, against 24% overall.
#   - OU44 CO₂ outliers: 91% occupied, against 52% overall.
# - Removing them would delete the signal Part II has to learn [Computed].

# ## 3.4 Data Transformation and Preprocessing
# 
# **Purpose:** put every room on the same regular 5-minute time grid, handle missing values, and create a few meaningful features.

# ### 3.4.1 Date/time processing: aggregation to a 5-minute grid
# - ROBOD, Aalborg and Graz record every 5 minutes; UCI, Aalto, OU44 and Munich every minute. A common step makes rooms comparable, and "15 minutes" becomes exactly 3 rows everywhere.
# - **Sensors:** mean of the readings in each interval (t − 5 min, t]. Only past and present readings are used.
# - **Occupancy:** the mean of 0/1 labels is the occupied share of the interval. The slot is 1 if it is at least 0.5 (majority rule).
# - **1-minute sources:** an interval with fewer than 3 of 5 readings is set to `NaN`.
# - The grid is built on `time_key` (UTC for Aalborg, Graz and OU44), so the repeated clock-change hour keeps both of its readings; `time` is then converted back to local clock time.
# - `resample` also creates rows for times **without** any reading. These unrecorded slots are counted in 3.4.2.

# **Small example first.** `resample("5min")` groups rows into 5-minute intervals and `.mean()` averages each interval:

# In[49]:


toy = pd.DataFrame({"time": pd.date_range("2024-01-01 08:01", periods=10, freq="1min"),
                    "co2": [500, 502, 504, 506, 508, 520, 530, 540, 550, 560]})
toy_5min = toy.set_index("time").resample("5min", closed="right", label="right").mean()
toy_5min        # 08:05 = mean of 08:01-08:05, 08:10 = mean of 08:06-08:10


# In[50]:


VALUE_COLUMNS = SENSORS + ["pressure_hpa", "occupancy", "occupant_count", "lighting_energy", "plug_energy",
                           "cooling_energy", "light_switch_on", "supply_airflow"]

# Sources that record every minute: 5 readings per 5-minute slot
READINGS_PER_SLOT = {"UCI": 5, "Aalto": 5, "OU44": 5, "Munich": 5}

room_grids = []
for room in data["room"].unique():
    room_data = data[data["room"] == room].set_index("time_key")       # UTC for Aalborg and Graz (no repeated hour)
    room_grid = room_data[VALUE_COLUMNS].resample("5min", closed="right", label="right").mean()
    readings = room_data["room"].resample("5min", closed="right", label="right").count()
    dataset_name = room_data["dataset"].iloc[0]
    if dataset_name in READINGS_PER_SLOT:                            # 1-minute sources: fewer than 3 of 5 readings -> NaN
        room_grid.loc[readings < 3, VALUE_COLUMNS] = np.nan
    room_grid["dataset"] = dataset_name
    room_grid["room"] = room
    room_grid["room_type"] = room_data["room_type"].iloc[0]
    room_grid = room_grid.reset_index()
    # local clock time for each slot (needed for hour of day)
    if dataset_name == "Aalborg" or dataset_name == "OU44":
        room_grid["time"] = room_grid["time_key"].dt.tz_localize("UTC").dt.tz_convert("Europe/Copenhagen").dt.tz_localize(None)
    elif dataset_name == "Graz":
        room_grid["time"] = room_grid["time_key"].dt.tz_localize("UTC").dt.tz_convert("Europe/Vienna").dt.tz_localize(None)
    else:
        room_grid["time"] = room_grid["time_key"]
    room_grids.append(room_grid)

grid = pd.concat(room_grids, ignore_index=True)
print("5-minute slots per dataset (including unrecorded periods):")
print(grid.groupby("dataset").size())


# In[51]:


# Occupied share -> 0/1 label. np.where turns NaN into 0, so NaN is put back afterwards.
occupied_share = grid["occupancy"].copy()
grid["occupancy"] = np.where(occupied_share >= 0.5, 1.0, 0.0)
grid.loc[occupied_share.isna(), "occupancy"] = np.nan
grid["occupant_count"] = grid["occupant_count"].round()

# How often does the majority rule matter? Only in slots with mixed labels (1-minute sources)
mixed = (occupied_share > 0) & (occupied_share < 1)
print("Slots with mixed labels:", mixed.groupby(grid["dataset"]).sum().to_dict())
print("Slots with a tie (exactly 0.5):", (occupied_share == 0.5).sum())


# - For the three 5-minute sources, aggregation does not change the labels: each slot contains exactly one reading. This is verified in 3.4.7.
# - For the 1-minute sources, only a few slots mix occupied and empty minutes (UCI 79, Aalto 213, Munich 467, OU44 929, i.e. 1-3% of their slots), and there are no ties. The majority rule therefore affects very few labels [Computed].

# ### 3.4.2 Missing values: three different things
# "Missing" can mean three different things. They have different causes and different treatments, so they are counted **separately**:
# 
# | Kind | Meaning | Data-quality problem? | Treatment |
# |---|---|---|---|
# | **Unrecorded period** | no reading at all in a 5-minute slot: the experiment or logger was not running (for example between Aalto campaigns, or ROBOD days that were not published) | **No**, it is how the data were collected | not filled; these slots are removed after the features are built |
# | **Missing sensor value** | the slot was recorded, but one sensor value is empty | Yes | short gaps filled (3.4.3) |
# | **Missing label** | the slot was recorded, but the occupancy label is empty | Yes (for supervised learning) | never filled; excluded from model training |
# 
# A sensor that a dataset never had (Aalborg humidity, Aalto light) is **not measured**, which is none of the three.

# In[52]:


grid["unrecorded"] = grid[SENSORS].isna().all(axis=1) & grid["occupancy"].isna()
labelled_slots_before_filling = grid["occupancy"].notna().sum()       # checked again in 3.4.7
recorded = grid[~grid["unrecorded"]]                                  # slots with at least one reading

missing_overview = pd.DataFrame({
    "grid slots": grid.groupby("dataset").size(),
    "unrecorded periods (%)": grid.groupby("dataset")["unrecorded"].mean() * 100,
    "recorded slots": recorded.groupby("dataset").size(),
    "missing label (% of recorded)": recorded["occupancy"].isna().groupby(recorded["dataset"]).mean() * 100,
}).loc[DATASETS].round(1)
missing_overview.to_csv(TABLES / "34_missing_overview.csv")
missing_overview


# In[53]:


# Missing sensor values, only inside recorded slots (NaN = the sensor is not measured in that dataset)
missing_pct = recorded[SENSORS].isna().groupby(recorded["dataset"]).mean() * 100
measured = recorded.groupby("dataset")[SENSORS].count() > 0
missing_pct = missing_pct.where(measured).loc[DATASETS].round(2)
missing_pct.to_csv(TABLES / "34_missing_sensor_values_percent.csv")
print("% of recorded slots with a missing sensor value:")
missing_pct


# In[54]:


aalborg_recorded = recorded[recorded["dataset"] == "Aalborg"]
labelled_by_hour = aalborg_recorded["occupancy"].notna().groupby(aalborg_recorded["time"].dt.hour).mean() * 100

plt.figure(figsize=(9, 3))
plt.bar(labelled_by_hour.index, labelled_by_hour.values, color=COLORS["Aalborg"], edgecolor="black")
plt.title("Aalborg: share of recorded 5-minute slots with a camera label, by hour")
plt.xlabel("Hour of day (local time)")
plt.ylabel("Labelled (%)")
plt.grid(axis="y", alpha=0.3)
save_figure("34_aalborg_labels_by_hour")
plt.show()


# **Interpretation**
# - **Unrecorded periods are not a data-quality problem.** They show how the data were collected [Computed]:
#   - Aalto: 98.5% of the grid between Feb 2024 and Nov 2025, because it consists of short laboratory campaigns.
#   - OU44: 87.4%, because its 79 recorded days per room are spread over March 2018 to February 2019.
#   - ROBOD: 69.3%, because only some days were published per room.
#   - UCI: 9.6%, the two gaps between its three files.
#   - Aalborg, Graz and Munich: almost continuous (0.1%, 0% and 0%).
# - **Missing sensor values** inside recorded slots are rare: 0-0.21%, except Graz (2.82%, almost entirely the frozen-logger period removed in 3.3.8) [Computed].
# - **Missing labels** matter only for Aalborg: 43.2% of recorded slots [Computed]. Graz has 0.1% (the clock-change hour); OU44 and Munich 0%.
#   - The Aalborg share depends on the hour of day (chart), so the missingness is explained by an observed variable. That is consistent with **MAR**, not MCAR [Interpretation].
#   - Unlabelled rows stay in the table for description but cannot be used for supervised learning.

# ### 3.4.3 Imputation of short sensor gaps
# **Method:** forward fill (`ffill`), within each room, for gaps of at most **15 minutes** (`limit=3`). Each filled slot is flagged in `sensor_filled`.
# 
# **Why this method**
# - Sensor readings form an ordered time series and change slowly. The last reading is a good estimate for the next few minutes. Lecture 3 recommends ffill for ordered data such as sensor logs.
# - It uses only **past** values, so it could also be used in real time. Backward fill or interpolation would use future values.
# - Mean or median ignore time: a gap at night would get a daytime average. A small test in **Appendix A** confirms that ffill is about 20-30 times more accurate than the mean or median on these data.
# - Longer gaps stay `NaN`. Part II handles them inside its pipeline, fitted on training data only.
# - **Labels are never filled.** A filled label would be invented ground truth.

# **Small example first.** `ffill(limit=3)` copies the last known value forward, but at most 3 times:

# In[55]:


toy_gaps = pd.Series([500, np.nan, np.nan, np.nan, np.nan, np.nan, 530])
pd.DataFrame({"with gaps": toy_gaps, "ffill(limit=3)": toy_gaps.ffill(limit=3)})   # gaps 4 and 5 stay NaN


# In[56]:


FILL_COLUMNS = SENSORS + ["pressure_hpa"]
was_missing = grid[FILL_COLUMNS].isna()
grid[FILL_COLUMNS] = grid.groupby("room")[FILL_COLUMNS].ffill(limit=3)      # 3 slots = 15 minutes
filled_cells = was_missing & grid[FILL_COLUMNS].notna()
grid["sensor_filled"] = np.where(filled_cells[SENSORS].any(axis=1), 1, 0)

print("Filled values per sensor:", filled_cells[SENSORS].sum().to_dict())
print("Slots with at least one filled value:", grid["sensor_filled"].sum())


# ### 3.4.4 Derived variable: humidity ratio
# - Relative humidity depends on temperature. The **humidity ratio** (kg water per kg dry air) measures the moisture itself, which people add by breathing.
# - Formula (Magnus):
#   - `p_sat = 610.94·exp(17.625·T/(T+243.04))` Pa
#   - `p_v = RH/100·p_sat`
#   - `W = 0.62198·p_v/(P − p_v)`
# - Air pressure used:
#   - ROBOD and Aalto: measured.
#   - Graz: standard atmosphere at 353 m [Assumption].
#   - Munich: standard atmosphere at 519 m [Assumption].
#   - UCI and OU44 (both near sea level): 1013.25 hPa.
#   - Aalborg: not possible (no humidity sensor).

# In[57]:


def humidity_ratio(temperature_c, humidity_pct, pressure_hpa):
    # kg water / kg dry air, from temperature (°C), relative humidity (%) and air pressure (hPa)
    p_sat = 610.94 * np.exp(17.625 * temperature_c / (temperature_c + 243.04))     # Pa
    p_vapour = humidity_pct / 100 * p_sat                                         # Pa
    return 0.62198 * p_vapour / (pressure_hpa * 100 - p_vapour)

# Check against the values that UCI publishes
our_values = humidity_ratio(uci_train_raw["Temperature"], uci_train_raw["Humidity"], 1013.25)
relative_error = (our_values - uci_train_raw["HumidityRatio"]).abs() / uci_train_raw["HumidityRatio"] * 100
print(f"Difference from UCI's own values: median {relative_error.median():.2f}%, maximum {relative_error.max():.2f}%")

grid["humidity_ratio"] = humidity_ratio(grid["temperature"], grid["humidity"], grid["pressure_hpa"])


# ### 3.4.5 Feature engineering
# 
# | Feature | Definition | Why it is meaningful |
# |---|---|---|
# | `light_log` | log(1 + light) | light is very skewed (0 at night, thousands of lux in sunlight) |
# | `co2_change_15min` | CO₂(now) − CO₂(15 min ago) = `diff(3)` | people breathe out CO₂, so it **rises** after people arrive, whatever the room's base level |
# | `humidity_ratio` | 3.4.4 | moisture added by people, independent of temperature |
# | `hour` | `time.dt.hour` | working schedules |
# | `is_weekend` | 1 on Saturday and Sunday | offices are mostly empty at weekends |
# 
# - Every feature uses only the **current or earlier** readings of the **same room**.
# - If the reading from 15 minutes ago is missing, the change is `NaN` (no guessing).
# - **Munich:** its file days are not consecutive calendar days, so the CO₂ change of the first 15 minutes of each day would subtract a reading from a different day. These values are set to `NaN`. Its weekday is unknown; because every Munich day contains occupied minutes, `is_weekend = 0` is used [Assumption].
# - `room_type` is **not** a feature: a model could learn "which building" instead of "is someone there". So no categorical input needs encoding in Part I.

# **Small example first.** `diff(3)` subtracts the value three rows earlier (the first three rows have no earlier value):

# In[58]:


toy_co2 = pd.Series([500, 505, 515, 530, 560, 600])
pd.DataFrame({"co2": toy_co2, "diff(3)": toy_co2.diff(3)})        # 530 - 500 = 30, 560 - 505 = 55, ...


# In[59]:


grid = grid.sort_values(["room", "time_key"]).reset_index(drop=True)  # diff() needs rows in time order

grid["light_log"] = np.log1p(grid["light"])
grid["co2_change_15min"] = grid.groupby("room")["co2"].diff(3)
grid["hour"] = grid["time"].dt.hour
grid["is_weekend"] = np.where(
    grid["time"].dt.day_of_week >= 5, 1, 0
)
# Munich has placeholder dates (3.3.3), so its weekday is unknown. All its 100 days contain occupied minutes (3.2.2):
# they are treated as working days [Assumption] -> is_weekend = 0.
is_munich = grid["dataset"] == "Munich"
grid.loc[is_munich, "is_weekend"] = 0
# Consecutive Munich file days are not consecutive calendar days, so the first 15 minutes of each Munich day
# have no valid "15 minutes earlier" value -> NaN (otherwise CO2 of a different day would be subtracted)
day_start = is_munich & (grid["time"].dt.hour == 0) & (grid["time"].dt.minute <= 15)
grid.loc[day_start, "co2_change_15min"] = np.nan
print("Munich slots whose CO2 change was set to NaN (start of a file day):", day_start.sum())

FEATURES = ["temperature", "humidity", "light_log", "co2", "humidity_ratio", "co2_change_15min", "hour", "is_weekend"]
grid.loc[grid["room"] == "UCI-Office", ["time", "co2", "co2_change_15min", "light", "light_log", "hour"]].iloc[100:105]


# - `diff(3)` subtracts the value 3 rows earlier, which on the regular grid is exactly 15 minutes earlier. This is why unrecorded slots were kept until now.
# - Next, the unrecorded slots are **filtered out**. They contain no information.

# ### 3.4.6 Steps deferred to Part II
# 
# | Step | Why not in Part I |
# |---|---|
# | Train / validation / test split | must be chronological per room; it is the first step of the modelling pipeline |
# | Scaling (StandardScaler, MinMax) | the mean, standard deviation, minimum and maximum must be learned from **training data only**; scaling everything now would leak test information |
# | Encoding | no categorical feature is used (`room_type` and `dataset` are identifiers, not inputs), so nothing needs encoding |
# | Class imbalance (class weights, resampling) | depends on the training split, and resampling must never touch the test set |
# | Feature selection | must be decided on training or validation data; Part I only reports which features look informative (3.5.5) |
# | Imputation of longer gaps | learned inside the pipeline from training data |

# In[60]:


features = grid[~grid["unrecorded"]].drop(columns=["unrecorded"]).reset_index(drop=True)
labelled = features[features["occupancy"].notna()].copy()
print("Recorded 5-minute rows:", len(features))
print("Rows with a label:", len(labelled))


# ### 3.4.7 Data quality validation
# 
# **Purpose:** verify with explicit checks that the final table is correct before it is analysed and passed to Part II.

# In[61]:


checks = []

checks.append(["time column is a datetime", pd.api.types.is_datetime64_any_dtype(features["time"])])
checks.append(["features and target are numeric",
               all(pd.api.types.is_numeric_dtype(features[c]) for c in FEATURES + ["occupancy"])])
EXPECTED_ROOMS = 20            # 15 rooms of the original five datasets + 3 OU44 rooms + 2 Munich offices
checks.append([f"{len(DATASETS)} datasets and {EXPECTED_ROOMS} rooms present",
               features["dataset"].nunique() == len(DATASETS) and features["room"].nunique() == EXPECTED_ROOMS])
checks.append(["no duplicate room + time_key", features.duplicated(subset=["room", "time_key"]).sum() == 0])

in_range = True
for sensor in SENSORS:
    values = features[sensor].dropna()
    if values.min() < VALID_RANGES[sensor][0] or values.max() > VALID_RANGES[sensor][1]:
        in_range = False
checks.append(["sensor values inside the valid ranges", in_range])


# In[62]:


checks.append(["labels are only 0 or 1", set(labelled["occupancy"].unique()) <= {0.0, 1.0}])
checks.append(["no label was filled", grid["occupancy"].notna().sum() == labelled_slots_before_filling])

# For the 5-minute sources, the labels before and after aggregation must be identical
for dataset_name in ["ROBOD", "Aalborg", "Graz"]:
    before = data.loc[data["dataset"] == dataset_name, "occupancy"]
    after = labelled.loc[labelled["dataset"] == dataset_name, "occupancy"]
    same = before.notna().sum() == len(after) and before.sum() == after.sum()
    checks.append([f"{dataset_name}: aggregation kept every label unchanged", same])

checks.append(["not-measured sensors stay empty (Aalborg humidity, Aalto light)",
               features.loc[features["dataset"] == "Aalborg", "humidity"].isna().all()
               and features.loc[features["dataset"] == "Aalto", "light"].isna().all()])


# In[63]:


# Past-only check: recompute the CO2 change on data that END halfway -> the values must not change
past_only = True
for room in grid["room"].unique():
    room_grid = grid[grid["room"] == room]
    past = room_grid[room_grid["time_key"] <= room_grid["time_key"].quantile(0.5)]
    known = past["co2_change_15min"].notna()        # Munich: start-of-day values were removed on purpose (3.4.5)
    if not np.allclose(past["co2"].diff(3)[known], past["co2_change_15min"][known]):
        past_only = False
checks.append([f"features use only past data (all {grid['room'].nunique()} rooms)", past_only])

EXCLUDED_INPUTS = ["occupant_count", "lighting_energy", "plug_energy", "cooling_energy", "light_switch_on", "supply_airflow"]
checks.append(["no excluded column is in the feature list", len(set(FEATURES) & set(EXCLUDED_INPUTS)) == 0])

quality = pd.DataFrame(checks, columns=["check", "passed"])
quality.to_csv(TABLES / "34_quality_checks.csv", index=False)
print("Checks passed:", quality["passed"].sum(), "of", len(quality))
quality


# In[64]:


# Remaining missing values in the labelled rows (%). 100 = sensor not measured in that dataset.
remaining_missing = (labelled[FEATURES].isna().groupby(labelled["dataset"]).mean() * 100).loc[DATASETS].round(1)
remaining_missing.to_csv(TABLES / "34_remaining_missing_percent.csv")
remaining_missing


# In[65]:


features.to_csv(PROCESSED / "occupancy_5min_all.csv.gz", index=False)
labelled.to_csv(PROCESSED / "occupancy_5min_labelled.csv.gz", index=False)
print("Saved", len(features), "rows (all) and", len(labelled), "labelled rows to data/processed/")


# **Result**
# - **All 13 checks pass** [Computed]:
#   - types, structure and duplicates are correct
#   - all values are inside the valid ranges
#   - labels are 0/1, and none was filled
#   - aggregation did not change any label of the 5-minute sources
#   - not-measured sensors were not filled
#   - the CO₂ change uses only past data
#   - no excluded column is in the feature list
# - The remaining missing values are:
#   - sensors that are not measured (100%)
#   - the 15 minutes after each gap (and at the start of each Munich day), where a change cannot be computed
#   - the Graz and OU44 frozen-logger periods
# - Part II handles these inside its pipeline.

# ## 3.5 Exploratory Data Analysis
# 
# **Purpose:** describe the prepared data and find the patterns, relationships, distributions, trends and anomalies that matter for Part II.
# 
# **Ground rules used in every subsection**
# - **Per dataset, never pooled.** The seven sources differ in sensors, time zone, labelling method and building, so a pooled statistic would mix these differences with the occupancy effect.
# - **Per room where it matters** (3.5.1, 3.5.2, 3.5.6, 3.5.8). Dataset-level numbers can hide differences between rooms.
# - **Labelled 5-minute slots only** (`labelled`, 461,498 rows). Missing labels are never filled.
# - **Sample sizes are shown**, because the datasets range from 2,790 to 301,943 labelled slots.
# - **Consecutive 5-minute slots are not independent observations.** A large number of rows is not the same as a large number of independent experiments, so no p-values are reported. Stability is checked instead by comparing the first and second half of each room's period (3.5.8).
# - **Association is not prediction.** A correlation or a gap between medians shows that a feature is related to occupancy. Only Part II measures whether a model can detect occupancy, and whether combining sensors helps.
# 
# | Subsection | Type of analysis | Research question |
# |---|---|---|
# | 3.5.1 Overview and room coverage | descriptive statistics, group-based | all |
# | 3.5.2 Target balance and label reliability | univariate (target), group-based | label reliability |
# | 3.5.3 Sensor distributions | univariate, distribution | RQ1 |
# | 3.5.4 Occupied vs empty | bivariate, group-based | RQ1 |
# | 3.5.5 Correlation and redundancy | bivariate and multivariate, correlation | RQ2 |
# | 3.5.6 Temporal patterns | trend (hour, weekday), group-based | RQ3 |
# | 3.5.7 Time-of-day check | bivariate, restricted to working hours | RQ2 |
# | 3.5.8 Room-level comparison | group-based (20 rooms), stability | RQ3 |
# 
# One helper function is defined first, because the same heatmap is drawn four times.

# In[66]:


def draw_heatmap(ax, table, colour_values, decimals, colour_label, vmin=-1, vmax=1):
    # Draw `table` as a coloured grid. Colours come from `colour_values` (same shape),
    # the numbers written in the cells come from `table`. Empty cells (NaN) stay blank.
    image = ax.imshow(colour_values, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
    plt.colorbar(image, ax=ax, label=colour_label)
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.{decimals}f}", ha="center", va="center", fontsize=8)


# ### 3.5.1 Overview and room coverage
# - **Dataset level:** rooms, recorded and labelled slots, period and occupied share. The occupied share is computed over **labelled** slots only (`mean` ignores missing labels).
# - **Room level:** every one of the 20 rooms with its counts and measured sensors, followed by explicit checks that no dataset or room is missing from the EDA.

# In[67]:


overview = features.groupby("dataset").agg(rooms=("room", "nunique"), recorded_slots=("room", "size"),
                                           labelled_slots=("occupancy", "count"),
                                           start=("time", "min"), end=("time", "max"),
                                           occupied_pct=("occupancy", "mean")).loc[DATASETS]
overview["occupied_pct"] = (overview["occupied_pct"] * 100).round(1)
overview.to_csv(TABLES / "35_overview.csv")
overview


# In[68]:


# Room-coverage table: one row per room, grouped by dataset AND room
room_rows = []
for (dataset_name, room), rows in features.groupby(["dataset", "room"]):
    labels = rows["occupancy"].dropna()
    measured = [sensor for sensor in SENSORS if rows[sensor].notna().any()]
    room_rows.append({"dataset": dataset_name, "room": room,
                      "recorded slots": len(rows),
                      "labelled slots": len(labels),
                      "missing labels (%)": round((1 - len(labels) / len(rows)) * 100, 1),
                      "empty": int((labels == 0).sum()),
                      "occupied": int((labels == 1).sum()),
                      "occupied (%)": round(labels.mean() * 100, 1),
                      "sensors measured": ", ".join(measured)})
room_coverage = pd.DataFrame(room_rows)
room_coverage["dataset"] = pd.Categorical(room_coverage["dataset"], categories=DATASETS, ordered=True)
room_coverage = room_coverage.sort_values(["dataset", "room"]).reset_index(drop=True)
room_coverage["included in EDA"] = np.where((room_coverage["empty"] > 0) & (room_coverage["occupied"] > 0), "yes", "no")
room_coverage.to_csv(TABLES / "35_room_coverage.csv", index=False)
room_coverage


# In[69]:


# Coverage checks: the EDA below must use every dataset and every room
ALL_ROOMS = sorted(labelled["room"].unique())
coverage_checks = {
    f"{len(DATASETS)} datasets in the labelled data": sorted(labelled["dataset"].unique()) == sorted(DATASETS),
    f"{EXPECTED_ROOMS} rooms in the labelled data": len(ALL_ROOMS) == EXPECTED_ROOMS,
    "every room has both classes": bool((room_coverage["included in EDA"] == "yes").all()),
    "room names are unique across datasets": labelled.groupby("room")["dataset"].nunique().max() == 1,
}
for check, passed in coverage_checks.items():
    print("PASS" if passed else "FAIL", "-", check)
print("Rooms:", ", ".join(ALL_ROOMS))


# **Result** [Computed]
# - **All 7 datasets and all 20 rooms** are in the labelled data, every room has both classes, and every room is used in every room-level analysis below (4 of 4 coverage checks pass).
# - Sizes differ by a factor of 100: from 2,790 labelled slots (Aalto) to 301,943 (Aalborg). Aalborg alone is 65% of all labelled slots, which is one more reason never to pool the datasets.
# - Periods range from about two weeks (UCI, 2015) to ten months (Aalborg, 2023); Aalto has 51 labelled laboratory days spread over 2024-2025, OU44 79 days per room between March 2018 and February 2019, Munich 80 + 20 days (placeholder dates, so its "2000" dates are not real).
# - **Missing labels are room-specific:** 33.7-53.9% in the six Aalborg rooms, 0.1% in Graz-A, 0% elsewhere. The occupied share is computed over labelled slots only.
# - **Sensors:** Aalborg has no humidity sensor and Aalto no light sensor in any room; all other rooms (including the 3 OU44 rooms and 2 Munich offices) have all four. These rooms are kept; the missing sensor is shown as "not measured" wherever it matters.

# ### 3.5.2 How balanced is the target, and how reliable are the labels?
# Four different things are separated here:
# - **Class imbalance:** how often a room is occupied (bar chart).
# - **Missing labels:** already measured in 3.4.2 (Aalborg 43.2%).
# - **Label instability:** how often the label switches, and how many occupied or empty episodes last only one 5-minute slot.
# - **Label errors:** cannot be measured without a second, independent ground truth. Instability is only a warning sign, because real short visits also produce short episodes.
# 
# **How switches are counted.** Only between two **consecutive** 5-minute slots of the same room that **both** have a label. The regular grid from 3.4 is used, so a missing label or an unrecorded period between two labels is never treated as a switch. Switches are divided by the number of **room-days** with labels, so rooms with more data or datasets with more rooms do not get higher rates.

# In[70]:


room_rate = labelled.groupby("room")["occupancy"].mean() * 100
room_dataset = labelled.groupby("room")["dataset"].first()
room_order = room_coverage["room"].tolist()                       # dataset order, then room
room_rate = room_rate[room_order]
bar_colors = [COLORS[room_dataset[room]] for room in room_order]

plt.figure(figsize=(15, 4.5))
plt.bar(room_rate.index, room_rate.values, color=bar_colors, edgecolor="black")
for dataset_name in DATASETS:
    plt.bar(0, 0, color=COLORS[dataset_name], label=dataset_name)      # empty bars, only for the legend
plt.axhline(50, color="grey", linestyle="--", linewidth=1)
plt.title(f"Share of labelled 5-minute slots that are occupied, per room (all {len(room_order)} rooms)")
plt.xlabel("Room")
plt.ylabel("Occupied (% of labelled slots)")
plt.xticks(rotation=45, ha="right")
plt.legend(ncol=7, fontsize=8)
plt.grid(axis="y", alpha=0.3)
save_figure("35_occupancy_by_room")
plt.show()


# In[71]:


# Label switches between consecutive labelled 5-minute slots, on the regular grid (grid is sorted by room and time_key)
grid = grid.sort_values(["room", "time_key"]).reset_index(drop=True)
previous_label = grid.groupby("room")["occupancy"].shift(1)          # label of the slot 5 minutes earlier (NaN if none)
both_labelled = grid["occupancy"].notna() & previous_label.notna()
grid["label_switch"] = np.where(both_labelled & (grid["occupancy"] != previous_label), 1, 0)

# Episodes: runs of identical labels; a new episode starts when the label changes or after a missing label
new_episode = (grid["occupancy"] != previous_label) | previous_label.isna()
grid["episode"] = new_episode.cumsum()
episodes = grid[grid["occupancy"].notna()].groupby("episode").agg(room=("room", "first"), length=("occupancy", "size"))

stability_rows = []
for room in room_order:
    room_grid = grid[grid["room"] == room]
    labelled_days = room_grid.loc[room_grid["occupancy"].notna(), "time"].dt.date.nunique()
    room_episodes = episodes[episodes["room"] == room]
    stability_rows.append({"dataset": room_dataset[room], "room": room,
                           "labelled room-days": labelled_days,
                           "consecutive labelled pairs": int(both_labelled[room_grid.index].sum()),
                           "switches": int(room_grid["label_switch"].sum()),
                           "switches per room-day": round(room_grid["label_switch"].sum() / labelled_days, 1),
                           "episodes": len(room_episodes),
                           "one-slot episodes (%)": round((room_episodes["length"] == 1).mean() * 100, 1)})
label_stability = pd.DataFrame(stability_rows)
label_stability.to_csv(TABLES / "35_label_stability_by_room.csv", index=False)
label_stability


# In[72]:


# Dataset summary: total switches / total labelled room-days (each room counts by its own days)
stability_by_dataset = label_stability.groupby("dataset", observed=True)[["switches", "labelled room-days"]].sum().loc[DATASETS]
stability_by_dataset["switches per room-day"] = (stability_by_dataset["switches"] / stability_by_dataset["labelled room-days"]).round(1)
short_min = label_stability.groupby("dataset")["one-slot episodes (%)"].min()
short_max = label_stability.groupby("dataset")["one-slot episodes (%)"].max()
stability_by_dataset["one-slot episodes (%), lowest room"] = short_min
stability_by_dataset["one-slot episodes (%), highest room"] = short_max
stability_by_dataset


# **Interpretation**
# - **Class imbalance** [Computed]: occupied share per room ranges from 5.4% (Aalborg-C) to 71.1% (ROBOD-Room4); 16 of 20 rooms are below 50%. Accuracy alone would be misleading; Part II needs metrics that look at both classes. OU44 is the exception among the datasets: about half of its slots are occupied (47-61% per room).
# - **Label instability** [Computed], counted only between consecutive labelled slots and per room-day:
#   - UCI 3.4, ROBOD 3.2 (2.4-4.1 per room), OU44 3.2 (2.7-3.7), Aalto 4.8, Munich 5.2 (4.9-6.2), Graz 6.1 (5.6-7.5), Aalborg 7.5 (4.5-11.6) switches per room-day.
#   - One-slot (5-minute) episodes: 4-17% of episodes in UCI, ROBOD, Aalto, OU44 and Munich, against 22-26% in Graz and 24-37% in Aalborg.
# - **Correction of the earlier version:** the previous code divided the switches of all rooms by the calendar days of the dataset, which inflated multi-room datasets (Aalborg had been reported as 38.4 per day). With the correct per-room-day rate, Aalborg is still the least stable source, but Graz is close to it.
# - **What this does and does not show:** frequent switches and very short episodes are a warning sign, not proof of label errors. They can come from detection drop-outs in automatic camera counts [Interpretation] or from real short visits. Real errors could only be measured against an independent second ground truth, which these datasets do not provide.
# - Aalborg remains secondary because of the combination of 43.2% missing labels (MAR by hour, 3.4.2) and the least stable labels, not because of instability alone.

# ### 3.5.3 How are the sensor values distributed?
# - One histogram per sensor and dataset (univariate, before splitting by occupancy).
# - The y-axis is the **share of slots (%)** in each bin, not the raw count, because the datasets differ in size by a factor of 100. The number of values `n` is in each panel title.
# - 40 equal-width bins over the observed range of each panel; values are in the original units.
# - "not measured" marks a sensor the source does not have. It is not zero and not missing data.

# In[73]:


hist_columns = {"temperature": "Temperature (°C)", "humidity": "Relative humidity (%)",
                "light": "Light (lux)", "co2": "CO₂ (ppm)"}
fig, axes = plt.subplots(4, len(DATASETS), figsize=(4 * len(DATASETS), 12))
for col_index, dataset_name in enumerate(DATASETS):
    subset = labelled[labelled["dataset"] == dataset_name]
    for row_index, column in enumerate(hist_columns):
        ax = axes[row_index, col_index]
        values = subset[column].dropna()
        if len(values) == 0:
            ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes, color="grey")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{dataset_name}", fontsize=9)
        else:
            weights = np.ones(len(values)) * 100 / len(values)               # each value counts as 100/n %
            ax.hist(values, bins=40, weights=weights, color=COLORS[dataset_name], edgecolor="white")
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{dataset_name} (n = {len(values):,})", fontsize=9)
        if col_index == 0:
            ax.set_ylabel("Share of slots (%)")
        ax.set_xlabel(hist_columns[column], fontsize=8)
plt.suptitle("Distribution of each sensor per dataset (labelled 5-minute slots; y = % of that dataset's slots)", y=1.0)
plt.tight_layout()
save_figure("35_sensor_histograms")
plt.show()


# In[74]:


skewness = labelled.groupby("dataset")[SENSORS].skew().loc[DATASETS].round(2)
print("Skewness (0 = symmetric, > 1 = long right tail; NaN = not measured):")
skewness


# **Interpretation**
# - **Light is strongly right-skewed** in every dataset that measures it (skewness 1.27 to 8.84) [Computed]: most slots are dark, a few are very bright. This justifies `light_log` (3.4.5) and Spearman correlation (3.5.5).
# - **CO₂ is right-skewed** (0.69 to 2.94) [Computed]: it stays near the background level most of the time and rises when people are present.
# - **Two peaks (multimodal)** [Computed]: UCI light (0 lux and about 400-500 lux), ROBOD humidity (about 60-64% and 76-84%) and Aalborg temperature (about 20-21 °C and 23-24 °C). Two operating states (lights on/off, air conditioning or season) are a likely reason [Interpretation].
# - **Levels differ between buildings**, for example ROBOD's median temperature is 6.7 °C higher than UCI's [Computed]. A threshold learned in one building cannot be applied to another without care.
# - **Limits:** the histograms mix all rooms of a dataset and recording periods of very different length (two weeks to ten months), so a shape can reflect one room or one season. The y-axis is a share, so heights are comparable across datasets; counts are given by `n`.

# ### 3.5.4 Do the sensors differ between empty and occupied rooms?
# - Boxplots per dataset: the box is the middle 50% (Q1-Q3), the line is the median, whiskers reach 1.5 × IQR.
# - **Outlier points are hidden in the picture only** (`showfliers=False`); they stay in the data (3.3.9). The number of slots in each class is printed under each box.
# - Light is shown as `log(1 + light)` so the boxes are not squeezed by very bright slots. The median table below uses the original units.
# - These are **dataset-level** comparisons that pool the rooms of a dataset; room-level differences are in 3.5.8.

# In[75]:


plot_columns = {"temperature": "Temperature (°C)", "humidity": "Relative humidity (%)",
                "light_log": "log(1 + light), light in lux", "co2": "CO₂ (ppm)"}
fig, axes = plt.subplots(4, len(DATASETS), figsize=(4 * len(DATASETS), 13))
for col_index, dataset_name in enumerate(DATASETS):
    subset = labelled[labelled["dataset"] == dataset_name]
    for row_index, column in enumerate(plot_columns):
        ax = axes[row_index, col_index]
        empty_values = subset.loc[subset["occupancy"] == 0, column].dropna()
        occupied_values = subset.loc[subset["occupancy"] == 1, column].dropna()
        if len(empty_values) == 0:
            ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes, color="grey")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            parts = ax.boxplot([empty_values, occupied_values], showfliers=False, patch_artist=True)
            parts["boxes"][0].set_facecolor(EMPTY_COLOR)
            parts["boxes"][1].set_facecolor(OCCUPIED_COLOR)
            ax.set_xticks([1, 2])
            ax.set_xticklabels([f"empty\nn={len(empty_values):,}", f"occupied\nn={len(occupied_values):,}"], fontsize=8)
            ax.grid(axis="y", alpha=0.3)
        if col_index == 0:
            ax.set_ylabel(plot_columns[column])
        if row_index == 0:
            ax.set_title(dataset_name, fontweight="bold")
plt.suptitle("Empty (blue) vs occupied (orange) per dataset; outlier points hidden in the plot, not removed from the data", y=1.0)
plt.tight_layout()
save_figure("35_boxplots_by_occupancy")
plt.show()


# In[76]:


difference_columns = ["temperature", "humidity", "light", "co2", "co2_change_15min"]
medians = labelled.groupby(["dataset", "occupancy"])[difference_columns].median()
median_difference = (medians.xs(1.0, level="occupancy") - medians.xs(0.0, level="occupancy")).loc[DATASETS].round(2)
median_difference.to_csv(TABLES / "35_median_difference.csv")
print("Median when occupied minus median when empty (original units: °C, %RH, lux, ppm, ppm per 15 min):")
median_difference


# **Interpretation**
# - **Light and CO₂ are higher when occupied in every dataset that measures them** [Computed]: median light +150 to +681 lux, median CO₂ +33 to +416 ppm.
# - The CO₂ gap differs more than ten-fold between datasets (ROBOD +33 ppm, OU44 +44 ppm, Munich +268 ppm, UCI +416 ppm). Room size and ventilation are plausible reasons: ROBOD and OU44 have large lecture rooms and study zones, Munich and UCI small offices [Interpretation].
# - **ROBOD and OU44 temperature and humidity are lower when occupied** (ROBOD −0.15 °C, −5.55 %RH; OU44 −0.38 °C, −1.96 %RH) [Computed]. Ventilation or air conditioning running while people are present is a possible reason [Interpretation]. For ROBOD this depends on the +8 h clock correction: with the published clock both are mostly higher when occupied (3.3.2).
# - The 15-minute CO₂ change is positive when occupied in six datasets (up to +63 ppm in Aalto and +45 ppm in Munich, but only +0.6 ppm in OU44) and zero in Aalborg [Computed].
# - **Overlapping boxes** (temperature, humidity) do not prove a sensor is useless: it may still help in combination with others. **Separated boxes** do not prove good classification either: a model must separate individual slots, not medians. Only Part II measures this.
# - These numbers pool the rooms of each dataset; 3.5.8 shows that rooms inside one dataset can differ a lot.

# ### 3.5.5 Which features are related to occupancy, and which repeat each other?
# - **Spearman ρ with occupancy**, per dataset. Spearman uses ranks, so it measures any *monotonic* relation (higher value → more often occupied), is not dominated by the very skewed light and CO₂ values, and works with a 0/1 target. Pairs with a missing value are left out; a column that is constant or not measured is left blank.
# - A low ρ does **not** prove a feature is useless: a non-monotonic relation (for example `hour`: empty at night, occupied at midday, empty in the evening) gives ρ ≈ 0.
# - **Pearson r between sensors**, per dataset, to find redundancy (two inputs carrying the same information).
# - Correlation is association, not causation, and not classification performance.

# In[77]:


spearman_rows = []
count_rows = []
for dataset_name in DATASETS:
    subset = labelled[labelled["dataset"] == dataset_name]
    row = {}
    counts = {}
    for feature in FEATURES:
        pair = subset[[feature, "occupancy"]].dropna()
        counts[feature] = len(pair)
        if pair[feature].nunique() > 1:                    # skip constant or not-measured columns
            row[feature] = pair[feature].corr(pair["occupancy"], method="spearman")
    spearman_rows.append(row)
    count_rows.append(counts)
spearman = pd.DataFrame(spearman_rows, index=DATASETS).reindex(columns=FEATURES).round(2)
spearman_n = pd.DataFrame(count_rows, index=DATASETS)
spearman.to_csv(TABLES / "35_spearman_with_occupancy.csv")
spearman_n.to_csv(TABLES / "35_spearman_sample_sizes.csv")

fig, ax = plt.subplots(figsize=(11, 4.8))
draw_heatmap(ax, spearman, spearman.values, 2, "Spearman ρ")
ax.set_title("Spearman correlation with occupancy per dataset (blank = not measured or constant)")
plt.tight_layout()
save_figure("35_correlation_with_occupancy")
plt.show()
print("Number of labelled slots used for each correlation (0 = not measured):")
spearman_n


# In[78]:


# Sensitivity: are the correlations driven by the forward-filled values (3.4.3)?
observed_only = labelled[labelled["sensor_filled"] == 0]
largest_change = 0
for dataset_name in DATASETS:
    subset = observed_only[observed_only["dataset"] == dataset_name]
    for feature in FEATURES:
        if pd.notna(spearman.loc[dataset_name, feature]):
            rho = subset[feature].corr(subset["occupancy"], method="spearman")
            largest_change = max(largest_change, abs(rho - spearman.loc[dataset_name, feature]))
print("Labelled slots with at least one filled value (%):", (labelled.groupby("dataset")["sensor_filled"].mean() * 100).round(2).loc[DATASETS].to_dict())
print("Largest change in Spearman rho when filled slots are removed:", round(largest_change, 3))


# In[79]:


# Sensor-to-sensor correlation (Pearson), for every dataset with the sensors it has
pair_columns = ["temperature", "humidity", "light_log", "co2", "humidity_ratio"]
fig, axes = make_panels(len(DATASETS), n_columns=4, width=6, height=4.6)
sensor_correlations = {}
for ax, dataset_name in zip(axes, DATASETS):
    subset = labelled[labelled["dataset"] == dataset_name]
    available = [column for column in pair_columns if subset[column].notna().any()]
    correlation = subset[available].corr(method="pearson").round(2)
    sensor_correlations[dataset_name] = correlation
    draw_heatmap(ax, correlation, correlation.values, 2, "Pearson r")
    ax.set_title(f"{dataset_name} (n = {len(subset):,})")
plt.suptitle("Sensor-to-sensor Pearson correlation per dataset (only the sensors each dataset measures)", y=1.02)
plt.tight_layout()
save_figure("35_sensor_correlation_by_dataset")
plt.show()

key_pairs = [("light_log", "co2"), ("temperature", "co2"), ("temperature", "light_log"), ("humidity", "humidity_ratio")]
pair_table = {}
for first, second in key_pairs:
    pair_table[f"{first} vs {second}"] = {name: sensor_correlations[name].loc[first, second]
                                          if first in sensor_correlations[name].index and second in sensor_correlations[name].index
                                          else np.nan for name in DATASETS}
pair_table = pd.DataFrame(pair_table)
pair_table.to_csv(TABLES / "35_sensor_pairs_by_dataset.csv")
pair_table


# **Multivariate view.**
# - **UCI scatter matrix:** every pair of the four sensors at once, coloured by occupancy. UCI is chosen because it is the only source with all four sensors, a single room and a short, clean recording; 2,000 random labelled slots (fixed seed) keep the plot readable. **Its pattern cannot be assumed for the other datasets.**
# - **Light vs CO₂ in each dataset with a light sensor** (UCI, ROBOD, Aalborg, Graz, OU44, Munich): the two strongest features, one panel per source (2,000 random slots each), so the UCI picture can be compared with the others.

# In[80]:


uci_sample = labelled[labelled["dataset"] == "UCI"].sample(n=2000, random_state=SEED)
point_colors = np.where(uci_sample["occupancy"] == 1, OCCUPIED_COLOR, EMPTY_COLOR)
pd.plotting.scatter_matrix(uci_sample[["temperature", "humidity", "light", "co2"]], c=point_colors,
                           figsize=(9, 9), alpha=0.4, s=6, diagonal="hist")
plt.suptitle("UCI only: pairs of sensors (blue = empty, orange = occupied; units °C, %RH, lux, ppm)", y=0.92)
save_figure("35_uci_scatter_matrix")
plt.show()


# In[81]:


LIGHT_DATASETS = ["UCI", "ROBOD", "Aalborg", "Graz", "OU44", "Munich"]
fig, axes = make_panels(len(LIGHT_DATASETS), n_columns=3, width=6.5, height=4.4)
for ax, dataset_name in zip(axes, LIGHT_DATASETS):
    subset = labelled[labelled["dataset"] == dataset_name].dropna(subset=["light_log", "co2"])
    sample = subset.sample(n=2000, random_state=SEED)
    for label_value, colour, name in [(0, EMPTY_COLOR, "empty"), (1, OCCUPIED_COLOR, "occupied")]:
        points = sample[sample["occupancy"] == label_value]
        ax.scatter(points["light_log"], points["co2"], s=6, alpha=0.4, color=colour, label=f"{name} (n={len(points)})")
    ax.set_title(f"{dataset_name}: 2,000 of {len(subset):,} slots")
    ax.set_xlabel("log(1 + light), light in lux")
    ax.set_ylabel("CO₂ (ppm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
save_figure("35_light_vs_co2_by_dataset")
plt.show()


# **Interpretation**
# - **Most related to occupancy** [Computed], per dataset, with 2,629 to 301,943 slots per correlation:
#   - light (`light_log`): ρ = 0.42 (Aalborg) to 0.83 (UCI); OU44 0.48, Munich 0.76
#   - CO₂: ρ = 0.27 (OU44) to 0.61 (Graz)
#   - CO₂ change: 0.04 (OU44) to 0.22 in most datasets, but 0.53 in Aalto and **0.64 in Munich**, where it is the second-strongest feature. In a small two-person office, CO₂ rises quickly when someone arrives [Interpretation].
# - **Temperature and humidity are weak and change sign** between datasets (temperature UCI +0.57, Munich +0.25, ROBOD −0.13, OU44 −0.09) [Computed]. The ROBOD sign depends on the clock correction (3.3.2).
# - **`hour` has ρ between −0.03 and 0.11, except ROBOD 0.30 and Munich 0.28** [Computed]. Occupancy clearly depends on the hour (3.5.6), but not monotonically (empty at night, occupied at midday, empty again in the evening), so a low ρ does not mean "useless". `is_weekend` is −0.22 to −0.34 in UCI, Aalborg and Graz, −0.07 in OU44, about 0 in Aalto (only 19 weekend slots), and blank for ROBOD (weekdays only) and Munich (all days treated as working days), where it is constant.
# - **Forward-filled values do not drive these results:** they are at most 0.26% of labelled slots, and removing them changes ρ by at most 0.005 [Computed].
# - **Sensor-to-sensor relations differ between buildings** [Computed]: light vs CO₂ r = 0.57 in Graz but 0.40 in UCI, 0.37 in OU44, 0.25 in Munich and only 0.14-0.17 in ROBOD and Aalborg; temperature vs light 0.67 in UCI, −0.04 in ROBOD. Graz is therefore a case study, not a general pattern.
# - **Humidity ratio vs relative humidity:** r = 0.87-0.99 in every dataset with both. This is expected **by construction**, because the humidity ratio is computed from relative humidity, temperature and pressure; it is not independent evidence. In Part II only one of the two should enter a model at a time, or the choice is made on training data.
# - **Scatter plots** [visual]: in UCI, light alone almost separates the classes (occupied slots mostly 430-480 lux, empty slots mostly 0 lux), and Munich looks similar. In ROBOD, Aalborg, Graz and especially OU44 the classes overlap much more in the light-CO₂ plane. So the UCI picture is optimistic and does not generalise.
# - These are associations. Correlation does not choose the features for Part II, and it does not show whether combining sensors helps; Part II tests both on training and validation data.

# ### 3.5.6 When are rooms occupied?
# - **Hour of day** per dataset, using local clock time (ROBOD after the +8 h sensor shift, which does not move the labels; Aalto on its published clock, time zone undocumented; Munich on its real clock time, placeholder dates). Hours with fewer than 30 labelled slots are not plotted.
# - **Weekday vs weekend**: a group with fewer than 288 labelled slots (one full day) is not drawn, and a dataset with no weekend data shows no bar. **No data is not the same as 0% occupied.**
# - **Room × hour heatmap**: the daily profile of every one of the 20 rooms.

# In[82]:


MIN_HOUR_SLOTS = 30                     # fewest labelled slots for an hour to be plotted
MIN_GROUP_SLOTS = 288                   # one full day of 5-minute slots

fig, axes = plt.subplots(1, 2, figsize=(17, 4.5), gridspec_kw={"width_ratios": [2, 1.2]})
for dataset_name in DATASETS:
    subset = labelled[labelled["dataset"] == dataset_name]
    by_hour = subset.groupby("hour")["occupancy"].agg(["mean", "size"])
    by_hour = by_hour[by_hour["size"] >= MIN_HOUR_SLOTS]
    label = dataset_name
    if dataset_name == "Aalto":
        label = "Aalto (published clock, time zone unknown)"
    if dataset_name == "Munich":
        label = "Munich (working days assumed)"
    axes[0].plot(by_hour.index, by_hour["mean"] * 100, color=COLORS[dataset_name], marker="o", markersize=3, label=label)
axes[0].set_title(f"Occupancy by hour of day (hours with at least {MIN_HOUR_SLOTS} labelled slots)")
axes[0].set_xlabel("Hour (local clock time)")
axes[0].set_ylabel("Occupied (% of labelled slots)")
axes[0].set_xticks(range(0, 24, 3))
axes[0].legend(fontsize=8, ncol=2)
axes[0].grid(alpha=0.3)

weekday_table = labelled.groupby(["dataset", "is_weekend"]).agg(slots=("occupancy", "size"),
                                                                occupied_pct=("occupancy", "mean"))
weekday_table["occupied_pct"] = (weekday_table["occupied_pct"] * 100).round(1)
labelled["day"] = labelled["time"].dt.date
weekday_table["days"] = labelled.groupby(["dataset", "is_weekend"])["day"].nunique()
weekday_table["plotted"] = np.where(weekday_table["slots"] >= MIN_GROUP_SLOTS, "yes", "no (too few slots)")
positions = np.arange(len(DATASETS))
for offset, weekend_value, colour, name in [(-0.2, 0, "#888888", "weekday"), (0.2, 1, "#cccccc", "weekend")]:
    for position, dataset_name in zip(positions, DATASETS):
        key = (dataset_name, weekend_value)
        if key in weekday_table.index and weekday_table.loc[key, "slots"] >= MIN_GROUP_SLOTS:
            axes[1].bar(position + offset, weekday_table.loc[key, "occupied_pct"], width=0.4, color=colour, edgecolor="black")
        else:
            axes[1].text(position + offset, 1, "n/a", ha="center", fontsize=8, rotation=90)
axes[1].bar(0, 0, color="#888888", label="weekday")
axes[1].bar(0, 0, color="#cccccc", label="weekend")
axes[1].set_xticks(positions)
axes[1].set_xticklabels(DATASETS)
axes[1].set_title("Weekday vs weekend (n/a = no or too little data)")
axes[1].set_ylabel("Occupied (% of labelled slots)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
save_figure("35_occupancy_by_time")
plt.show()
weekday_table.to_csv(TABLES / "35_weekday_weekend.csv")
weekday_table


# In[83]:


# Daily profile of every room: occupied % per room and hour (grey = no labelled slot at that hour)
room_hour = labelled.groupby(["room", "hour"])["occupancy"].mean().unstack() * 100
room_hour = room_hour.reindex(index=room_order, columns=range(24))
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_facecolor("#bbbbbb")                                      # hours without data (NaN) show this grey
image = ax.imshow(room_hour.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
plt.colorbar(image, ax=ax, label="Occupied (% of labelled slots)")
ax.set_xticks(range(24))
ax.set_yticks(range(len(room_order)))
ax.set_yticklabels(room_order)
ax.set_xlabel("Hour (local clock time)")
ax.set_title(f"Occupancy by hour for each of the {len(room_order)} rooms (grey = no labelled slots at that hour)")
plt.tight_layout()
save_figure("35_room_hour_heatmap")
plt.show()


# **A closer look at OU44 at night.** The heatmap shows OU44 rooms labelled "occupied" in the middle of the night, which is unusual for a university building. The check below compares night slots (02:00-04:59) labelled occupied with night slots labelled empty: if people were really there, light and CO₂ should be higher.

# In[84]:


night = labelled[(labelled["dataset"] == "OU44") & (labelled["hour"] >= 2) & (labelled["hour"] <= 4)]
night_table = night.groupby(["room", "occupancy"]).agg(slots=("co2", "size"), median_people=("occupant_count", "median"),
                                                       median_light_lux=("light", "median"), median_co2=("co2", "median")).round(1)
nights_with_label = night.groupby(["room", night["time"].dt.date])["occupancy"].mean() > 0.5
print("Nights (02:00-04:59) mostly labelled occupied, per room:", nights_with_label.groupby(level=0).sum().to_dict(),
      "of", night["time"].dt.date.nunique(), "nights")
night_table


# **Interpretation**
# - **Daily pattern** [Computed]: in UCI, Aalborg, Graz and Munich occupancy rises between 07:00 and 09:00 and falls after 16:00-18:00, with a dip around 12:00-13:00 (lunch). ROBOD stays occupied into the evening (still 22% at 23:00); ROBOD-Room4 is also partly occupied after midnight. Munich Office A is often used late (24% at 21:00).
# - **OU44 is busy almost all working day** (more than 90% occupied between 09:00 and 13:00) **and still 23-31% "occupied" between 00:00 and 05:00** [Computed]. The check above shows that these night labels come with a **dark room** (median 0 lux) and the **same CO₂** as empty nights, mostly a count of 1-2 people. OU44-Room2 is labelled occupied on 31 of 63 nights. A door-counting camera that misses a person leaving keeps a count above 0 until it is corrected, so these night labels are most likely **counting errors** [Interpretation]. They are kept as published (labels are never changed in this project), but they make OU44's labels less reliable and are a reason for its secondary role.
# - **Room level** (heatmap): rooms of the same dataset share the daily shape but differ in intensity, for example Aalborg-C is rarely occupied at any hour while Aalborg-D is occupied about 45-57% of the time between 09:00 and 17:00.
# - **Weekends** [Computed]: 0.0% occupied in UCI (4 weekend days), 1.0% in Aalborg (61 days), 0.9% in Graz (28 days), but 22.8% in OU44 (9 days; study zones are also used at weekends, plus the night counting problem).
#   - ROBOD has **no weekend data** (weekdays only). Its weekend value is missing, not zero.
#   - Munich has no dates, so it has no weekend information; all its days are treated as working days.
#   - Aalto has only 19 weekend slots on 1 day, so no weekend rate is reported.
# - **Time-zone caveats:** Aalto's hours use the published clock and may be shifted [Assumption]; ROBOD's hours are local time, and its sensor clock correction does not move the labels.
# - **For Part II:** the strong daily pattern means a model can look accurate just by learning the clock. An hour-only baseline is needed (3.5.7).

# ### 3.5.7 Is it the sensor or just the time of day?
# - Light and CO₂ follow the daily schedule even without people (daylight, ventilation), and occupancy follows the same schedule. Part of their correlation with occupancy could simply mean "it is daytime".
# - **Sensitivity check:** recompute Spearman ρ only on **weekday slots stamped 09:00-16:55** (`hour` 9 to 16), when a room can plausibly be either empty or occupied. If a feature stays related to occupancy there, it carries some information beyond the clock.
# - This is a **restricted-subset sensitivity analysis, not a causal control**: daylight still varies within working hours, and the class balance changes (most working-hour slots are occupied), which by itself changes correlations. The decisive test is the **hour-only baseline** in Part II.
# - Aalto is left out: its time zone is undocumented, so "09:00-16:55" cannot be placed on its local clock. Munich is included: its clock time is real, and all its days are treated as working days (3.4.5).

# In[85]:


working_hours = (labelled["hour"] >= 9) & (labelled["hour"] <= 16) & (labelled["is_weekend"] == 0)
time_check = []
for dataset_name in ["UCI", "ROBOD", "Aalborg", "Graz", "OU44", "Munich"]:      # datasets with a light sensor
    subset = labelled[labelled["dataset"] == dataset_name]
    daytime = subset[working_hours[subset.index]]
    for feature in ["light_log", "co2", "co2_change_15min"]:
        time_check.append({"dataset": dataset_name, "feature": feature,
                           "rho, all slots": subset[feature].corr(subset["occupancy"], method="spearman"),
                           "rho, weekdays 09:00-16:55": daytime[feature].corr(daytime["occupancy"], method="spearman"),
                           "n, all": len(subset), "n, weekdays 09:00-16:55": len(daytime),
                           "occupied in subset": int(daytime["occupancy"].sum()),
                           "empty in subset": int((daytime["occupancy"] == 0).sum()),
                           "occupied %, all": round(subset["occupancy"].mean() * 100, 1),
                           "occupied %, subset": round(daytime["occupancy"].mean() * 100, 1)})
time_check = pd.DataFrame(time_check).round(2)
time_check.to_csv(TABLES / "35_time_of_day_check.csv", index=False)
time_check


# **Interpretation**
# - Inside weekday slots 09:00-16:55, the subsets are still large (860 to 71,712 slots) and contain both classes (117 to 41,134 empty slots) [Computed].
# - **Light:** ρ falls in every dataset: UCI 0.83 → 0.46, ROBOD 0.72 → 0.40, Graz 0.71 → 0.43, Aalborg 0.42 → 0.33, Munich 0.76 → 0.53, and in OU44 from 0.48 to **−0.03** [Computed]. A large part of light's apparent strength comes from the day-night cycle; in OU44 almost all of it.
# - **CO₂ level:** falls in UCI (0.54 → 0.26), Graz (0.61 → 0.36) and Munich (0.33 → 0.24), stays similar in ROBOD (0.34 → 0.33) and OU44 (0.27 → 0.23) and rises slightly in Aalborg (0.41 → 0.48) [Computed].
# - **CO₂ change:** rises in UCI (0.22 → 0.34) and Graz (0.21 → 0.33), stays high in Munich (0.64 → 0.61), changes little in ROBOD, Aalborg and OU44 [Computed]. It reacts to arrivals and departures rather than to the clock [Interpretation].
# - All correlations stay positive (0.05 to 0.61) except OU44 light [Computed]. This **suggests** that the sensors carry information beyond the time of day in most datasets; it does not prove it. In OU44 the rooms are occupied in 87.5% of these slots, so the sensors have very few empty working-hour slots to tell apart.
# - **Why this is not a full control:** daylight still changes between 09:00 and 17:00, and the class balance changes strongly (UCI 23% → 86% occupied, Aalborg 12% → 43%, OU44 52% → 88%), which alone changes correlations.
# - **For Part II:** an **hour-only baseline** (hour and weekday as the only inputs) must be trained and evaluated like any other model. A sensor model is only evidence of detecting people if it beats that baseline.

# ### 3.5.8 Is the occupancy signal the same in every room?
# - For **each of the 20 rooms** (grouped by dataset and room): median when occupied minus median when empty, in original units.
# - **Sample sizes** per class are reported. A difference is marked *reliable* only if each class has at least 288 slots (one day) **and** the difference has the same sign in the first and second half of the room's labelled period.
# - The **split-half check** replaces p-values: consecutive slots are not independent, but two separate time periods are a fairer test of whether a difference is a stable property of the room. It also previews the chronological split of Part II.
# - **Heatmap colours** are scaled per column (each sensor divided by its largest absolute room difference), so colours compare rooms **within** a sensor, not sensors with each other. The numbers in the cells are the real differences.

# In[86]:


signature_sensors = ["co2", "light", "temperature", "humidity"]
signature_rows = []
for (dataset_name, room), rows in labelled.groupby(["dataset", "room"]):
    rows = rows.sort_values("time_key")
    half = len(rows) // 2
    parts = {"all": rows, "first half": rows.iloc[:half], "second half": rows.iloc[half:]}
    entry = {"dataset": dataset_name, "room": room,
             "n empty": int((rows["occupancy"] == 0).sum()), "n occupied": int((rows["occupancy"] == 1).sum())}
    for part_name, part in parts.items():
        occupied_median = part.loc[part["occupancy"] == 1, signature_sensors].median()
        empty_median = part.loc[part["occupancy"] == 0, signature_sensors].median()
        for sensor in signature_sensors:
            entry[f"{sensor}, {part_name}"] = occupied_median[sensor] - empty_median[sensor]
    signature_rows.append(entry)
signatures = pd.DataFrame(signature_rows).set_index("room").loc[room_order]

room_difference = pd.DataFrame({sensor: signatures[f"{sensor}, all"] for sensor in signature_sensors})
same_sign = pd.DataFrame({sensor: np.sign(signatures[f"{sensor}, first half"]) == np.sign(signatures[f"{sensor}, second half"])
                          for sensor in signature_sensors})
enough_data = (signatures["n empty"] >= MIN_GROUP_SLOTS) & (signatures["n occupied"] >= MIN_GROUP_SLOTS)

room_table = signatures[["dataset", "n empty", "n occupied"]].copy()
for sensor in signature_sensors:
    room_table[f"{sensor} diff"] = room_difference[sensor].round(1)
    halves = (signatures[f"{sensor}, first half"].round(1).astype(str) + " / "
              + signatures[f"{sensor}, second half"].round(1).astype(str))
    room_table[f"{sensor} 1st/2nd half"] = np.where(room_difference[sensor].isna(), "-", halves)
    room_table[f"{sensor} reliable"] = np.where(room_difference[sensor].isna(), "not measured",
                                                np.where(same_sign[sensor] & enough_data, "yes", "no"))
room_table.to_csv(TABLES / "35_room_signatures.csv")
print("Rooms in the table:", len(room_table), f"| all {len(ALL_ROOMS)} rooms present:", sorted(room_table.index) == ALL_ROOMS)
room_table


# In[87]:


scaled = room_difference / room_difference.abs().max()         # each column divided by its largest absolute value
fig, ax = plt.subplots(figsize=(8, 9))
draw_heatmap(ax, room_difference, scaled.values, 1, "Colour: difference / largest |difference| of that sensor")
ax.set_xticklabels(["CO₂ (ppm)", "light (lux)", "temperature (°C)", "humidity (%RH)"], rotation=0, ha="center")
for i, room in enumerate(room_difference.index):
    for j, sensor in enumerate(signature_sensors):
        if room_table.loc[room, f"{sensor} reliable"] == "no":
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", edgecolor="grey", linewidth=0))
ax.set_title(f"Median occupied − median empty, per room (all {len(room_difference)} rooms)\n"
             "numbers = real difference; colour scaled within each sensor; hatched = not reliable")
plt.tight_layout()
save_figure("35_room_signatures")
plt.show()


# **Interpretation**
# - **All 20 rooms** are in the table and the heatmap (check printed above) [Computed]. Every room has at least 953 slots per class, so no room is excluded for lack of data.
# - **Light** is higher when occupied in every room with a light sensor (+26 to +812 lux), and the sign is the same in both halves of every room's period [Computed].
# - **CO₂** is higher when occupied in all 20 rooms, but the size varies strongly: from +21.5 ppm (ROBOD-Room2) to +416 ppm (UCI-Office) among the reliable rooms; the two Munich offices are near the top (+223 and +371 ppm), the three OU44 rooms near the bottom (+40 to +68 ppm). ROBOD-Room5 (+2.7 ppm) is **not reliable**: its difference is −7.6 ppm in the first half and +11.2 ppm in the second [Computed]. A large library is a possible reason for such a small CO₂ effect [Interpretation].
# - **Temperature and humidity** are inconsistent: temperature is not reliable in 7 of 20 rooms (mostly Aalborg, where the sign flips between halves), humidity in 6 of 20; ROBOD and OU44 rooms are mostly cooler and drier when occupied [Computed].
# - **Even reliable differences change over time** (UCI CO₂ +563 ppm in the first half, +312 ppm in the second; Graz-A +136 vs +297 ppm; Munich-B light +640 vs +312 lux) [Computed]. A model trained on the earlier period and tested on the later one (the chronological split of Part II) will meet this shift.
# - **For Part II:** evaluate per dataset; transfer to an unseen room or building is a secondary experiment that is expected to be hard; temperature and humidity need to prove their value on validation data.

# ## 3.6 Analytical Findings

# This section summarises the evidence from 3.2-3.5 and turns it into decisions for Part II. Labels: [Computed] = measured in this notebook, [Doc] = from the dataset documentation, [Assumption] = a decision that cannot be verified from the data, [Interpretation] = a possible explanation.
# 
# The research questions of Section 2 are answered in: RQ1 → 3.6.2; RQ2 → 3.6.2-3.6.3; RQ3 → 3.6.4; label reliability → 3.6.4-3.6.5.
# 
# ### 3.6.1 Main characteristics of the data
# - **7 independent public datasets, 20 rooms**, 461,498 labelled 5-minute slots (691,164 recorded) [Computed]. Sizes range from 2,790 (Aalto) to 301,943 labelled slots (Aalborg); periods from about two weeks (UCI, 2015) to ten months (Aalborg, 2023) (3.5.1).
# - **Different environments:** an office in Belgium (UCI), university rooms in tropical Singapore (ROBOD), Danish offices (Aalborg), Austrian offices (Graz), a Finnish laboratory (Aalto), a Danish lecture room and study zones (OU44) and two German double offices (Munich) [Doc].
# - **Sensors:** all four sensors in UCI, ROBOD, Graz, OU44 and Munich; no humidity in Aalborg; no light in Aalto [Computed].
# - **Labels:** seven different labelling methods (3.2.3); 43.2% of Aalborg's recorded slots have no label, all other rooms have 0-0.1% [Computed]. Labels are used only as the target; no model input comes from cameras.
# - **Target imbalance:** 5.4% to 71.1% occupied per room (3.5.2) [Computed].
# 
# ### 3.6.2 Which variables appear important?
# - **Light** (ρ 0.42-0.83) and **CO₂** (ρ 0.27-0.61) are associated with occupancy in every dataset that measures them; light is higher when occupied in all 19 rooms with a light sensor, CO₂ in all 20 (3.5.5, 3.5.8) [Computed].
# - **CO₂ change over 15 minutes** is weaker overall (0.04-0.22) but strong in Aalto (0.53) and Munich (0.64), and becomes stronger inside working hours in UCI and Graz (3.5.7) [Computed].
# - **Temperature, humidity and humidity ratio** are weak and change sign between buildings (3.5.5, 3.5.8) [Computed].
# - **Time features:** occupancy follows a strong daily and weekly pattern (3.5.6), even though `hour` has a low monotonic correlation.
# - These are **promising associations, not demonstrated predictive value**. Whether a sensor, or a combination of sensors, actually detects occupancy is tested in Part II. Sensor fusion is a hypothesis, not a result.
# 
# ### 3.6.3 Relationships between variables
# - With the target: light and CO₂ moderate to strong; part of it is time of day (light ρ falls to 0.33-0.53 inside weekday working hours, and to −0.03 in OU44, 3.5.7) [Computed].
# - Between sensors: relations **differ by building** (light vs CO₂ r = 0.14-0.57) [Computed]. Graz is not representative of all datasets.
# - **Humidity ratio and relative humidity:** r = 0.87-0.99, redundant **by construction** (one is computed from the other) [Computed].
# - Scatter plots: in UCI and Munich light alone almost separates the classes; in the other datasets the classes overlap much more (3.5.5) [visual].
# 
# ### 3.6.4 Unusual observations and patterns
# - Strongly right-skewed light (skewness up to 8.84) and CO₂; several two-peak distributions (3.5.3) [Computed].
# - Outliers are kept: many of them are occupied periods (3.3.9) [Computed].
# - Label instability: Aalborg 7.5 and Graz 6.1 switches per room-day, with 22-37% of their episodes lasting one 5-minute slot, against 3.2-5.2 and 4-17% elsewhere (3.5.2) [Computed].
# - ROBOD: temperature and humidity lower when occupied (with the +8 h correction), ROBOD-Room4 partly occupied at night; ROBOD has no weekends (3.5.4, 3.5.6) [Computed].
# - **OU44 "occupied" at night** in dark rooms without a CO₂ rise (Room2 on 31 of 63 nights): most likely door-counting errors (3.5.6) [Computed, Interpretation].
# - Room signatures differ strongly and change over time (CO₂ +21.5 to +416 ppm among reliable rooms; UCI +563 → +312 ppm between halves) (3.5.8) [Computed].
# 
# ### 3.6.5 Data-quality problems and limitations
# - **Missing labels:** Aalborg 43.2%, MAR by hour; never filled (3.4.2) [Computed].
# - **Unstable or doubtful labels:** Aalborg and Graz (flicker); OU44 (night-time counts); whether these are errors cannot be proven without a second ground truth.
# - **Frozen sensors:** 1,260 readings set to missing (Graz 1,080, OU44 180) (3.3.8) [Computed].
# - **Different label methods** across datasets, so occupancy rates are not compared as if measured the same way [Doc].
# - **ROBOD clock:** indoor sensors shifted +8 h because of evidence in the data, against the documentation [Assumption]; light, temperature and humidity results depend on it, CO₂ does not (3.3.2).
# - **Time zones and dates:** UCI assumed Belgian local time; Aalto undocumented; Munich has no real dates (placeholder dates, all days treated as working days) [Assumption].
# - **Sensor availability:** no humidity in Aalborg, no light in Aalto.
# - **Small or short samples:** UCI about two weeks (29 arrivals); Aalto 2,790 slots and only 19 weekend slots; Munich Office B only 20 days.
# - **Imputation:** short gaps (≤ 15 min) forward-filled and flagged; tested only on UCI (Appendix A); filled values are ≤ 0.26% of labelled slots and do not change the correlations (≤ 0.005).
# - **Dependence:** consecutive slots are not independent, so row counts overstate the amount of independent evidence; no p-values are reported.
# - **Air pressure:** standard atmosphere for Graz, Munich, UCI and OU44 [Assumption]. **ROBOD and OU44 licences:** none published [Doc]. **Privacy:** the inputs are environmental only, but several datasets used cameras to create the labels, and occupancy data can reveal routines.
# 
# ### 3.6.6 Implications for Part II
# - **Separate evaluation per dataset:** UCI, ROBOD and Graz primary; Aalborg, OU44 and Munich secondary; Aalto supplementary/descriptive. No pooled training set.
# - **Chronological train/validation/test split per room**, no random shuffling (room signatures change over time, 3.5.8).
# - **Baselines:** majority class and **hour-only** (hour + weekday); sensor models must beat both. This is especially important for OU44, whose light signal disappears inside working hours.
# - **Sensor-fusion comparison:** single-sensor models vs all-sensor models on the same split, to test, not assume, the benefit of fusion.
# - **Pipeline fitted on training data only:** scaling, imputation of longer gaps, any class weighting, and the choice between humidity and humidity ratio.
# - **Metrics for imbalance:** precision, recall, F1, balanced accuracy and the confusion matrix (not accuracy alone).
# - **ROBOD sensitivity:** repeat with `ROBOD_SHIFT_HOURS = 0`.
# - **Aalborg and OU44:** handle as noisier labels; report their results separately.
# 
# ### Findings table
# 
# | Finding | Evidence (section) | Interpretation | Decision for Part II |
# |---|---|---|---|
# | All 7 datasets and 20 rooms usable; both classes in every room | 3.5.1 coverage checks 4/4 | Room-level analysis is complete | Evaluate per dataset; report per room where possible |
# | Strong imbalance, 5.4-71.1% occupied per room | 3.5.2 | Accuracy would mislead | F1, balanced accuracy, recall, precision, confusion matrix; majority baseline |
# | Light ρ 0.42-0.83, CO₂ ρ 0.27-0.61 | 3.5.5 | Most promising inputs | Single-sensor models for light and CO₂ |
# | Light ρ falls to 0.33-0.53 in weekday working hours (OU44: −0.03) | 3.5.7 | Part of the signal is the clock | Hour-only baseline is mandatory |
# | CO₂ change strong in Munich (0.64) and Aalto (0.53), stronger in working hours in UCI and Graz | 3.5.5, 3.5.7 | Reacts to arrivals and departures | Keep `co2_change_15min` |
# | Temperature/humidity weak, sign changes | 3.5.5, 3.5.8 | Building-specific | Include only if validation improves |
# | Humidity ratio vs RH r 0.87-0.99 | 3.5.5 | Redundant by construction | Use one of them, chosen on training data |
# | Sensor relations differ by building (light-CO₂ r 0.14-0.57) | 3.5.5 | No single correlation structure | No pooling; fusion tested per dataset |
# | CO₂ signature +21.5 to +416 ppm and changes between halves | 3.5.8 | Rooms differ and drift | Chronological split; cross-room transfer only secondary |
# | Aalborg: 43.2% labels missing, 7.5 switches per room-day | 3.4.2, 3.5.2 | Least reliable labels | Secondary dataset, results reported separately |
# | OU44: "occupied" at night in dark rooms | 3.5.6 | Probable counting errors | Secondary dataset; compare with the hour baseline |
# | Munich: no real dates | 3.2.2, 3.3.1 | Weekday unknown | Working days assumed; split by file-day order |
# | ROBOD light/temperature/humidity depend on +8 h shift | 3.3.2 | Unverifiable clock assumption | Repeat ROBOD with shift 0 |
# | Filled values ≤ 0.26%, change ρ ≤ 0.005 | 3.5.5 | Imputation does not distort EDA | Keep `sensor_filled`; impute longer gaps inside the pipeline |
# 
# Processed data for Part II: `data/processed/occupancy_5min_labelled.csv.gz`.

# ---
# ## Appendices to Part I (optional supplementary material)
# These analyses support decisions made above but are not needed to follow the main pipeline.

# ### Appendix A. Imputation test: mean, median, forward fill, backward fill
# - Known UCI readings are hidden on purpose, each method fills them, and the error against the true value is measured (mean absolute error, MAE), as in Practice 4.
# - Real sensor failures usually create **consecutive** gaps, not single scattered values. So gaps of three lengths are tested:
#   - 1 slot (5 minutes): a single missing value
#   - 3 slots (15 minutes): the longest gap that 6.3 fills
#   - 6 slots (30 minutes): longer than the limit, to see how fast the error grows
# - 100 gap positions per length and sensor, chosen at random among places where the gap and the slots just before and after it were really recorded. Each gap is tested on its own.
# - Forward fill puts the last reading **before** the gap into every hidden slot; backward fill puts the first reading **after** the gap. Mean and median use all other readings.
# - The test uses `recorded` (3.4.2): the UCI slots with real readings, before any filling.

# In[88]:


uci_recorded = recorded[recorded["room"] == "UCI-Office"]

gap_test = []
for gap_length in [1, 3, 6]:
    for sensor in SENSORS:
        series = uci_recorded[sensor].reset_index(drop=True)
        grid_position = uci_recorded.index.to_series().reset_index(drop=True)
        # valid start: the slot before, the gap and the slot after are all recorded and consecutive on the grid
        valid_starts = []
        for start in range(1, len(series) - gap_length):
            end = start + gap_length                                     # first slot after the gap
            if grid_position[end] - grid_position[start - 1] == gap_length + 1:
                valid_starts.append(start)
        chosen = pd.Series(valid_starts).sample(n=100, random_state=SEED)

        errors = {"mean": [], "median": [], "forward fill": [], "backward fill": []}
        for start in chosen:
            end = start + gap_length
            true_values = series.iloc[start:end]
            other_values = series.drop(true_values.index)
            errors["mean"].append((true_values - other_values.mean()).abs().mean())
            errors["median"].append((true_values - other_values.median()).abs().mean())
            errors["forward fill"].append((true_values - series.iloc[start - 1]).abs().mean())
            errors["backward fill"].append((true_values - series.iloc[end]).abs().mean())
        for method in errors:
            gap_test.append({"gap": f"{gap_length * 5} min", "method": method, "sensor": sensor,
                             "MAE": np.mean(errors[method])})

gap_test = pd.DataFrame(gap_test).pivot_table(index=["gap", "method"], columns="sensor", values="MAE")[SENSORS]
gap_test = gap_test.reindex(["5 min", "15 min", "30 min"], level="gap").round(2)
gap_test.to_csv(TABLES / "A_imputation_test.csv")
gap_test


# **Result** [Computed]
# - For gaps of 5, 15 and 30 minutes, forward fill has a much smaller error than mean or median for every UCI sensor:
#   - CO₂: 12-21 ppm with forward fill, against 221-253 ppm with mean or median (about 10-18 times smaller).
#   - Light: 5-31 lux, against 128-187 lux.
#   - Temperature: 0.03-0.09 °C, against 0.79-0.98 °C.
# - The error of forward fill **grows with the gap length** (light: 5 → 13 → 31 lux). This supports filling only short gaps (≤ 15 minutes, 3.4.3) and leaving longer ones empty.
# - Backward fill is similar, but it uses a **future** value, which a real-time system cannot know.
# 
# **Limits of this test**
# - Only UCI, only gaps of 5-30 minutes, and gaps placed at random positions. Real failures may cluster at particular times (for example during maintenance), and other buildings may behave differently.
# - The conclusion is therefore limited to: *for short gaps in slowly changing UCI sensor data, forward fill is far more accurate than mean or median imputation.*

# ### Appendix B. How fast do the sensors react when people arrive?
# - An **arrival** is a 5-minute slot labelled occupied directly after a slot labelled empty, in the same room.
# - For each arrival, we measure how much each sensor has changed relative to the slot just before the arrival, from 30 minutes before to 60 minutes after.
# 
# **Method note:** the analysis uses the **regular 5-minute grid** (`grid`, unrecorded slots included). A shift of one row is therefore always exactly 5 minutes, and an "arrival" can never jump across a recording gap.

# In[89]:


grid = grid.sort_values(["room", "time_key"]).reset_index(drop=True)
previous_label = grid.groupby("room")["occupancy"].shift(1)
is_arrival = (grid["occupancy"] == 1) & (previous_label == 0)
print("Arrivals per dataset:", grid.loc[is_arrival, "dataset"].value_counts().to_dict())

arrival_curves = []
for sensor in ["co2", "temperature", "light"]:
    value_before = grid.groupby("room")[sensor].shift(1)                   # 5 minutes before the arrival
    for step in range(-6, 13):                                             # -30 ... +60 minutes
        value_at_step = grid.groupby("room")[sensor].shift(-step)
        change = (value_at_step - value_before)[is_arrival]
        mean_change = change.groupby(grid.loc[is_arrival, "dataset"]).mean()
        for dataset_name in mean_change.index:
            arrival_curves.append({"dataset": dataset_name, "sensor": sensor, "minutes": step * 5,
                                   "change": mean_change[dataset_name]})
arrival_curves = pd.DataFrame(arrival_curves).dropna()
arrival_curves.to_csv(TABLES / "B_arrival_response.csv", index=False)


# In[90]:


fig, axes = plt.subplots(1, 3, figsize=(19, 4.2))
y_labels = {"co2": "CO₂ change (ppm)", "temperature": "Temperature change (°C)", "light": "Light change (lux)"}
for ax, sensor in zip(axes, y_labels):
    for dataset_name in DATASETS:
        curve = arrival_curves[(arrival_curves["dataset"] == dataset_name) & (arrival_curves["sensor"] == sensor)]
        if len(curve) > 0:
            ax.plot(curve["minutes"], curve["change"], color=COLORS[dataset_name], label=dataset_name)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(sensor + " around an arrival")
    ax.set_xlabel("Minutes from arrival")
    ax.set_ylabel(y_labels[sensor])
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout()
save_figure("B_arrival_response")
plt.show()


# **Result and interpretation** [Computed]
# - **Light** rises in the same 5-minute slot as the arrival (UCI +128 lux, Munich +148 lux, Graz +60 lux). It is the fastest signal. In OU44 it does not rise at the arrival (−1 lux; +22 lux after one hour), which fits the doubtful OU44 labels and its many daylight hours.
# - **CO₂** rises gradually: after 60 minutes, +152 ppm (UCI), +278 ppm (Aalto), +66 ppm (Munich), +40 ppm (Graz), +25 ppm (ROBOD), +20 ppm (Aalborg), +11 ppm (OU44).
# - **Temperature** changes very little (≤ 0.5 °C in one hour).
# 
# **Caveats**
# - Light was already rising before some arrivals (UCI −96 lux at −10 min relative to −5 min). Morning daylight and arrivals happen at the same time, so part of the light rise is not caused by people.
# - Labels are 5-minute values, so the arrival time is only known to within ±5 minutes.
# - An earlier version used the filtered labelled rows. There, 33 "arrivals" jumped across recording gaps. This version uses the regular grid. The overall pattern (light fast, CO₂ slow) is unchanged.

# ### Appendix C. Energy use and ventilation (descriptive only)
# - Are lights and cooling used while rooms are labelled empty?
# - Does ventilation airflow change CO₂ in the Aalto lab?

# In[91]:


robod_rows = labelled[labelled["dataset"] == "ROBOD"]
energy = []
for room in robod_rows["room"].unique():
    rows = robod_rows[robod_rows["room"] == room]
    is_empty = rows["occupancy"] == 0
    energy.append({"room": room,
                   "time empty (%)": round(is_empty.mean() * 100, 1),
                   "lighting used while empty (%)": round(rows.loc[is_empty, "lighting_energy"].sum() / rows["lighting_energy"].sum() * 100, 1),
                   "cooling used while empty (%)": round(rows.loc[is_empty, "cooling_energy"].sum() / rows["cooling_energy"].sum() * 100, 1)})
energy = pd.DataFrame(energy).set_index("room")
energy.to_csv(TABLES / "C_robod_energy_while_empty.csv")
display(energy)

aalborg_rows = labelled[labelled["dataset"] == "Aalborg"].dropna(subset=["light_switch_on"])
lights_on = aalborg_rows[aalborg_rows["light_switch_on"] >= 0.5]
print("Aalborg: share of lights-on slots with nobody in the room (%):")
print(((lights_on["occupancy"] == 0).groupby(lights_on["room"]).mean() * 100).round(1).to_dict())


# In[92]:


aalto_occupied = labelled[(labelled["dataset"] == "Aalto") & (labelled["occupancy"] == 1)].dropna(subset=["supply_airflow", "co2"])
print("Aalto, occupied slots: Spearman correlation airflow vs number of people:",
      round(aalto_occupied["supply_airflow"].corr(aalto_occupied["occupant_count"], method="spearman"), 2))


# **Interpretation (descriptive only)**
# - ROBOD: 9-54% of cooling energy and 9-40% of lighting energy were used while rooms were labelled empty [Computed].
# - Aalborg: 17-31% of slots with lights on had nobody in the room according to the camera [Computed].
# - These are shares of use, **not savings.** Pre-cooling, cleaning staff, short absences and label errors all contribute.
# - Aalto: airflow was increased together with the number of people in the experiments (ρ = 0.35), so the effect of ventilation on CO₂ cannot be separated. No ventilation effect is claimed.

# ---
# # Part II: Machine Learning
# 
# **Input:** the labelled 5-minute table saved at the end of 3.4.7 (`data/processed/occupancy_5min_labelled.csv.gz`). Part II reads it from that file, so it starts from exactly the data Part I wrote and does not repeat any cleaning. It also means Part II can be re-run on its own once Part I has been run once.
# 
# **Numbering** follows the project description:
# 
# | Project description | Notebook section |
# |---|---|
# | 4 Objective | 4 Objective and research questions |
# | 5.1 Problem Definition | 5.1 |
# | 5.2 Dataset Preparation for Modeling | 5.2.1 features and leakage, 5.2.2 missing values, 5.2.3 chronological split, 5.2.4 pipelines, 5.2.5 class imbalance |
# | 5.3 Model Selection | 5.3 two baselines and five algorithms |
# | 5.4 Model Training | 5.4 training, validation, hyperparameter tuning |
# | 5.5 Model Evaluation | 5.5 test metrics, confusion matrices, ROC curves |
# | 5.6 Model Comparison | 5.6 comparison tables and sensor-fusion experiments A-F |
# | 5.7 Best Model Selection | 5.7 |
# | 5.8 Model Interpretation | 5.8 |
# | Demo | 6 saved model and interactive prediction |
# | Checks | 7 quality-control checks |
# | Conclusions | 8 answers to RQ1-RQ4 of Part II and limitations |
# 
# Note: the sensor-fusion **experiments A-F** (5.6) are experiments, not appendices; the appendices of Part II are **D-H** at the end.

# In[93]:


# Part II output folders. ROOT, RAW, PROCESSED, DATASETS and COLORS are the same as in Part I (Section 2 setup cells).
# From here on, figures go to figures/part2 and tables to results/part2 (Part I: figures/part1 and results/part1).
PART1_TABLES = ROOT / "results" / "part1"
FIGURES = ROOT / "figures" / "part2"
TABLES = ROOT / "results" / "part2"
MODELS = ROOT / "models"
for folder in [FIGURES, TABLES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

ROLE = {"UCI": "primary", "ROBOD": "primary", "Graz": "primary",
        "Aalborg": "secondary", "OU44": "secondary", "Munich": "secondary", "Aalto": "supplementary"}
# save_figure() from Part I uses FIGURES, so it now saves into figures/part2
print("Part II figures:", FIGURES)


# ## 4. Objective and Research Questions
# 
# **Objective of Part II.** To find out whether environmental sensors can detect if a room is occupied, whether combining sensors (sensor fusion) works better than single sensors, and whether the sensors add information beyond the daily schedule, separately for each of the seven datasets.
# 
# The research questions below are the **predictive questions of Part II**. They build on the descriptive questions of Part I (Section 2, answered in 3.6).
# 
# | | Research question (Part II) | Answered by |
# |---|---|---|
# | RQ1 | How accurately can occupancy be detected using individual environmental sensors? | Experiment A (5.6.3) |
# | RQ2 | Does combining environmental sensors improve classification performance? | Experiments B and D (5.6.3, 5.6.4) |
# | RQ3 | How does performance vary between rooms and datasets? | 5.5, Experiment F (5.6.7) |
# | RQ4 | Do sensor-based models provide information beyond time-of-day patterns? | Experiment C (5.6.5) |
# | Extra | Are the ROBOD conclusions sensitive to the +8 h clock assumption from Part I? | Experiment E (5.6.6) |
# 
# **Dataset roles (from Part I).** Primary: UCI, ROBOD, Graz. Secondary: Aalborg (43% of labels missing, least stable labels, no humidity), OU44 (lecture room and study zones, camera counts that also show people at night) and Munich (occupant-entered labels, no real dates, two offices). Supplementary: Aalto (small laboratory campaigns, no light, unknown time zone, renovated in 2025).
# 
# **The rule for the seven datasets.** In 5.1-5.8 they are **never merged into one training set**. Every model is trained and tested inside one dataset, because the buildings, sensors and labelling methods differ (Part I, 3.2 and 3.6).
# 
# **One exception: the universal model (5.9).** A user of the final system should not have to choose a dataset. Section 5.9 therefore builds **one** model from the **strong** datasets only (selected by a fixed rule on the results of 5.7) and tests it on buildings it has never seen. The seven dataset-specific models above are not changed by this.
# 
# | | Extra research question | Answered by |
# |---|---|---|
# | RQ5 | Can one model, trained on several buildings, detect occupancy in a building it has never seen? | 5.9 |

# ## 5.1 Problem Definition
# 
# **Research problem.** Buildings heat, cool, ventilate and light rooms that are often empty. Knowing whether a room is occupied lets a building react. Cameras could answer the question, but they are privacy-invasive. The question is whether cheap environmental sensors (temperature, humidity, light, CO₂) are enough.
# 
# **Type of learning: supervised.** Every 5-minute slot in the training data has a known answer (occupied or not). The model learns the mapping from sensor readings to that answer and is then judged on later slots it has never seen.
# 
# **Type of task: binary classification.**
# - The target has exactly two categories: **0 = unoccupied, 1 = occupied**.
# - Classification predicts a category (and a probability for it). Regression predicts a number on a continuous scale, such as a temperature or a price.
# - A regression model on a 0/1 target would output values like 0.37 or 1.2, which are not valid classes or probabilities. That is why Linear Regression is not used as a classifier here. Logistic Regression, despite its name, is a classification model: it outputs a probability between 0 and 1.
# - Predicting the **number** of people (occupant count) would be a regression problem. It is outside the scope.
# 
# | Component | Definition in this project |
# |---|---|
# | Unit of analysis | one room during one 5-minute slot |
# | Input features X | environmental measurements and derived features from Part I (5.2.1) |
# | Target y | `occupancy` (0 = unoccupied, 1 = occupied); in Part I it was set to 1 when the labelled occupant count is above 0 |
# | Model output | predicted class (0/1) and the probability of class 1 |
# | Evaluation | chronological train/validation/test split per room; F1 and balanced accuracy as main metrics (5.5) |
# 
# **Privacy qualification.** The model inputs contain no images or personal data. Several datasets created their **labels** with cameras, and this project uses those existing labels for training. The claim is "less invasive than cameras at prediction time", not "fully private".
# 
# **Main assumptions and limitations carried over from Part I**
# - ROBOD indoor sensors are shifted by +8 h (evidence-based assumption, tested again in Experiment E).
# - Aalborg labels are incomplete (43% missing) and flicker more often; results are secondary evidence.
# - Aalto: published clock with unknown time zone; laboratory campaigns; no light sensor.
# - UCI: only 17 days, so its test period is short.
# - OU44: some labels say "occupied" at night with the light off and no CO₂ rise (Part I, 3.5); they are kept as published, so part of the OU44 errors are label errors.
# - Munich: the published files have day numbers but no dates, so placeholder dates are used (day 1 = 1 January 2000) and every day is treated as a working day; `is_weekend` is 0 for all Munich slots.
# - No energy savings or HVAC control are claimed: the project only measures classification performance.

# In[94]:


# Part II starts from the file saved by Part I in 3.4.7 (same rows and columns as the Part I table "labelled")
labelled_file = PROCESSED / "occupancy_5min_labelled.csv.gz"
if not labelled_file.exists():
    raise FileNotFoundError("Run Part I (Sections 1-3) first: 3.4.7 writes " + str(labelled_file))

data = pd.read_csv(labelled_file, parse_dates=["time", "time_key"])
data = data.sort_values(["dataset", "room", "time_key"]).reset_index(drop=True)
print("Rows:", len(data), "| columns:", data.shape[1])
print("Datasets:", data["dataset"].nunique(), "| rooms:", data["room"].nunique())
print("Labels:", sorted(data["occupancy"].unique()), "| missing labels:", data["occupancy"].isna().sum())
data.head(3)


# In[95]:


# The target per dataset: how many slots, and how many of them are occupied
target_table = data.groupby("dataset").agg(rooms=("room", "nunique"), labelled_slots=("occupancy", "size"),
                                           occupied_slots=("occupancy", "sum"), occupied_pct=("occupancy", "mean")).loc[DATASETS]
target_table["occupied_slots"] = target_table["occupied_slots"].astype(int)
target_table["occupied_pct"] = (target_table["occupied_pct"] * 100).round(1)
target_table["role"] = [ROLE[name] for name in target_table.index]
target_table


# ## 5.2 Dataset Preparation for Modeling
# 
# Wrong splitting or preprocessing can make a model look much better than it is. This section fixes the features, the rows, the split and the preprocessing **before** any model is trained.
# 
# ### 5.2.1 Feature selection and leakage audit
# 
# **Rule:** a column may be an input only if (1) it is an environmental measurement or derived from one, (2) it would be available at prediction time, and (3) it does not contain the answer directly or indirectly.

# In[96]:


# Role of every column in the Part I table
column_roles = [
    ["dataset, room, room_type", "identifier", "used to group, split and report; never an input (the model must not learn 'which room')"],
    ["time, time_key", "identifier", "used for the chronological split; raw timestamps are not inputs"],
    ["occupancy", "TARGET (y)", "never an input"],
    ["temperature, humidity, co2", "input", "environmental measurement"],
    ["light", "replaced", "light_log = log(1 + light) is used instead (Part I 3.4: light is very skewed)"],
    ["light_log", "input", "log of the light measurement"],
    ["co2_change_15min", "input (derived)", "CO2 now minus CO2 15 minutes earlier: past values only (checked below)"],
    ["humidity_ratio", "input (derived)", "absolute humidity from temperature, RH and pressure"],
    ["pressure_hpa", "not an input", "only used to compute humidity_ratio; constant (assumed) for UCI and Graz"],
    ["hour, is_weekend", "time input", "only in the time baseline and the 'ENV + TIME' experiment"],
    ["sensor_filled", "not an input", "provenance flag (value forward-filled); used for a sensitivity check"],
    ["occupant_count", "EXCLUDED (leakage)", "occupancy is defined from it (count > 0)"],
    ["lighting_energy, plug_energy, cooling_energy", "EXCLUDED (leakage)", "ROBOD energy use is caused by the occupants (direct proxy)"],
    ["light_switch_on", "EXCLUDED (leakage)", "Aalborg light switch is operated by occupants (direct proxy)"],
    ["supply_airflow", "EXCLUDED (leakage)", "Aalto ventilation was controlled by the experiment / occupancy"],
]
pd.DataFrame(column_roles, columns=["column(s)", "role", "reason"])


# In[97]:


TARGET = "occupancy"
EXCLUDED = ["occupant_count", "lighting_energy", "plug_energy", "cooling_energy", "light_switch_on", "supply_airflow"]

# Feature sets for the experiments. 'fixed' sets need every listed sensor;
# 'all available' sets keep only the features that a dataset measures.
FEATURE_SETS = {
    "CO2":                  {"features": ["co2"], "kind": "fixed"},
    "Light":                {"features": ["light_log"], "kind": "fixed"},
    "Temperature":          {"features": ["temperature"], "kind": "fixed"},
    "Humidity":             {"features": ["humidity"], "kind": "fixed"},
    "CO2 change":           {"features": ["co2_change_15min"], "kind": "fixed"},
    "CO2 + Light":          {"features": ["co2", "light_log"], "kind": "fixed"},
    "CO2 + Temperature":    {"features": ["co2", "temperature"], "kind": "fixed"},
    "Light + Temperature":  {"features": ["light_log", "temperature"], "kind": "fixed"},
    "ENV":                  {"features": ["temperature", "humidity", "light_log", "co2"], "kind": "all available"},
    "ENV + derived":        {"features": ["temperature", "humidity", "light_log", "co2", "co2_change_15min", "humidity_ratio"],
                             "kind": "all available"},
    "ENV + derived + TIME": {"features": ["temperature", "humidity", "light_log", "co2", "co2_change_15min", "humidity_ratio",
                                          "hour", "is_weekend"], "kind": "all available"},
}
SINGLE_SETS = ["CO2", "Light", "Temperature", "Humidity", "CO2 change"]
FUSION_SETS = ["CO2 + Light", "CO2 + Temperature", "Light + Temperature", "ENV", "ENV + derived"]
TIME_FEATURES = ["hour", "is_weekend"]

# Which features does each dataset actually measure? (a feature that is always missing is 'not measured')
MEASURED = {}
for dataset_name in DATASETS:
    subset = data[data["dataset"] == dataset_name]
    MEASURED[dataset_name] = [column for column in ["temperature", "humidity", "light_log", "co2", "co2_change_15min",
                                                    "humidity_ratio", "hour", "is_weekend"] if subset[column].notna().any()]

def features_for(set_name, dataset_name):
    # The list of input columns for one feature set in one dataset, or None if the dataset cannot support it
    wanted = FEATURE_SETS[set_name]["features"]
    available = [feature for feature in wanted if feature in MEASURED[dataset_name]]
    if FEATURE_SETS[set_name]["kind"] == "fixed" and len(available) < len(wanted):
        return None
    return available

availability = pd.DataFrame({name: [", ".join(features_for(set_name, name)) if features_for(set_name, name) else "not measured"
                                    for set_name in FEATURE_SETS] for name in DATASETS}, index=list(FEATURE_SETS))
availability


# In[98]:


# Leakage checks: the target and the excluded columns must not appear in any feature set
all_inputs = set()
for set_name in FEATURE_SETS:
    all_inputs = all_inputs | set(FEATURE_SETS[set_name]["features"])
print("Target in any feature set:", TARGET in all_inputs)
print("Excluded column in any feature set:", len(all_inputs & set(EXCLUDED)) > 0)
print("Identifiers in any feature set:", len(all_inputs & {"dataset", "room", "room_type", "time", "time_key"}) > 0)


# **Is `co2_change_15min` past-only?** Part I computed it as `co2(t) - co2(t - 15 min)` per room on the regular 5-minute grid. If that is true, it must equal the CO₂ value of the same room exactly 15 minutes **earlier**. The check below looks up that earlier value by time and compares. A feature that used a future value (for example `co2(t + 15 min)`) would fail this check.

# In[99]:


earlier = data[["room", "time_key", "co2"]].copy()
earlier["time_key"] = earlier["time_key"] + pd.Timedelta(minutes=15)     # move each reading 15 minutes forward
earlier = earlier.rename(columns={"co2": "co2_15min_earlier"})
check = data[["room", "time_key", "co2", "co2_change_15min"]].merge(earlier, on=["room", "time_key"], how="inner")
check = check.dropna()
difference = (check["co2"] - check["co2_15min_earlier"] - check["co2_change_15min"]).abs()
print("Rows compared:", len(check))
print("Largest difference between co2_change_15min and co2(t) - co2(t - 15 min):", round(difference.max(), 9))


# **Result.** The difference is zero (up to rounding) for every row where the earlier reading is in the table, so `co2_change_15min` uses only the current and an earlier value. It is safe as an input.
# 
# ### 5.2.2 Missing values
# 
# Policy from Part I (kept unchanged):
# - **Labels are never filled.** The file contains only labelled slots; an unlabelled slot is not treated as "empty".
# - Sensor gaps of up to 15 minutes were forward-filled in Part I (past values only) and flagged in `sensor_filled`.
# - Longer gaps are still missing, and `co2_change_15min` is missing for the first 15 minutes after a gap.
# 
# **Decision for Part II: one common set of model rows per dataset.** A row is used only if **every** environmental feature that the dataset measures is present.
# - Why: if each feature set dropped its own missing rows, the CO₂-only model and the all-sensor model would be tested on different rows, and the comparison would not be fair.
# - Why not impute: very few rows are affected (table below), and imputing would need extra assumptions. No imputer is needed in the pipelines.
# - Downside: a few slots right after recording gaps are not evaluated.

# In[100]:


model_rows = []
missing_table = []
for dataset_name in DATASETS:
    subset = data[data["dataset"] == dataset_name]
    needed = features_for("ENV + derived", dataset_name)          # every environmental feature of this dataset
    complete = subset.dropna(subset=needed)
    model_rows.append(complete)
    missing_table.append({"dataset": dataset_name, "labelled slots": len(subset), "rows with all features": len(complete),
                          "rows left out": len(subset) - len(complete),
                          "left out (%)": round((len(subset) - len(complete)) / len(subset) * 100, 2),
                          "forward-filled rows kept (%)": round(complete["sensor_filled"].mean() * 100, 2)})
model_data = pd.concat(model_rows, ignore_index=True)
missing_table = pd.DataFrame(missing_table)
missing_table.to_csv(TABLES / "52_missing_rows.csv", index=False)
missing_table


# ### 5.2.3 Chronological train / validation / test split
# 
# **Why not `train_test_split` (random split, as in the labs)?** Neighbouring 5-minute slots are almost identical (CO₂ and temperature change slowly). With a random split, the test set would contain slots whose neighbours, 5 minutes earlier and later, are in the training set. The model would be tested on near-copies of its training data, and the score would be too optimistic. A real system is trained on the past and used in the future, so the split must follow time. Appendix H compares both splits on the data of this project.
# 
# **Rule used**
# 1. Split **each room separately**, so every room appears in every part (no room is lost).
# 2. Split by **whole calendar days**, not by rows: the earliest 70% of a room's labelled days = **train**, the next 15% = **validation**, the last 15% = **test**. Cutting at midnight keeps each day in one part. Rooms are almost always empty at night, so midnight is a natural gap between parts.
# 3. **Train** is used to fit models, **validation** to choose hyperparameters, feature sets and models, and **test** only once, for the final numbers.
# 
# **Exception: UCI.** Its 70/15/15 day split would make the validation part the weekend of 14-15 February, with no occupied slot at all, so nothing could be tuned. UCI is therefore split at fixed dates: train 2-12 February, validation 13-15 February (Friday to Sunday), test 16-18 February (Monday to Wednesday morning).

# In[101]:


def split_room_by_days(room_rows):
    # Returns a Series with 'train' / 'validation' / 'test' for every row of ONE room, by whole calendar days
    days = room_rows["time"].dt.normalize()
    if room_rows["room"].iloc[0] == "UCI-Office":                 # exception explained above
        day_of_month = room_rows["time"].dt.day
        return pd.Series(np.where(day_of_month <= 12, "train", np.where(day_of_month <= 15, "validation", "test")),
                         index=room_rows.index)
    unique_days = sorted(days.unique())
    n_days = len(unique_days)
    train_days = unique_days[:round(n_days * 0.70)]
    validation_days = unique_days[round(n_days * 0.70):round(n_days * 0.85)]
    split = np.where(days.isin(train_days), "train", np.where(days.isin(validation_days), "validation", "test"))
    return pd.Series(split, index=room_rows.index)

model_data["split"] = ""
for room in model_data["room"].unique():
    in_room = model_data["room"] == room
    model_data.loc[in_room, "split"] = split_room_by_days(model_data[in_room])

print(model_data["split"].value_counts())


# In[102]:


# Split table: dates, rows and class balance of every part of every room
split_rows = []
for (dataset_name, room), room_rows in model_data.groupby(["dataset", "room"]):
    for part in ["train", "validation", "test"]:
        rows = room_rows[room_rows["split"] == part]
        split_rows.append({"dataset": dataset_name, "room": room, "part": part,
                           "first day": rows["time"].min().date(), "last day": rows["time"].max().date(),
                           "days": rows["time"].dt.date.nunique(), "rows": len(rows),
                           "occupied": int(rows[TARGET].sum()), "occupied (%)": round(rows[TARGET].mean() * 100, 1)})
split_table = pd.DataFrame(split_rows)
split_table["dataset"] = pd.Categorical(split_table["dataset"], categories=DATASETS, ordered=True)
split_table = split_table.sort_values(["dataset", "room"]).reset_index(drop=True)
split_table.to_csv(TABLES / "52_split_table.csv", index=False)
split_table


# In[103]:


# Checks on the split
problems = split_table[(split_table["occupied"] < 30) | (split_table["occupied"] == split_table["rows"])]
print("Rooms present in all three parts:",
      all(model_data[model_data["split"] == part]["room"].nunique() == model_data["room"].nunique()
          for part in ["train", "validation", "test"]))
latest_train = model_data[model_data["split"] == "train"].groupby("room")["time"].max()
earliest_validation = model_data[model_data["split"] == "validation"].groupby("room")["time"].min()
latest_validation = model_data[model_data["split"] == "validation"].groupby("room")["time"].max()
earliest_test = model_data[model_data["split"] == "test"].groupby("room")["time"].min()
print("Train ends before validation starts (every room):", (latest_train < earliest_validation).all())
print("Validation ends before test starts (every room):", (latest_validation < earliest_test).all())
print("Parts with fewer than 30 occupied slots (too few for reliable recall / F1):")
problems[["dataset", "room", "part", "rows", "occupied"]]


# In[104]:


# Timeline: one line per room, coloured by part (shows gaps and the position of the test days)
part_colors = {"train": "#9db7d5", "validation": "#f2a600", "test": "#c0392b"}
fig, axes = make_panels(len(DATASETS), n_columns=4, width=5.8, height=4.2)
for ax, dataset_name in zip(axes, DATASETS):
    rooms = sorted(model_data.loc[model_data["dataset"] == dataset_name, "room"].unique())
    for position, room in enumerate(rooms):
        room_rows = model_data[model_data["room"] == room]
        room_days = room_rows.groupby(room_rows["time"].dt.normalize())["split"].first()
        for part, colour in part_colors.items():
            days = room_days[room_days == part].index
            ax.scatter(days, [position] * len(days), color=colour, s=12, marker="s", label=part if position == 0 else None)
    ax.set_yticks(range(len(rooms)))
    ax.set_yticklabels(rooms, fontsize=8)
    title = dataset_name
    if dataset_name == "Munich":
        title = "Munich (placeholder dates = day numbers)"
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, loc="upper left")
plt.suptitle("Chronological split by calendar day (each square = one labelled day)", y=1.01)
plt.tight_layout()
save_figure("52_split_timeline")
plt.show()


# **What the split shows**
# - All 20 rooms appear in train, validation and test, and in every room the three parts follow each other in time.
# - One part is too small for reliable recall and F1: **ROBOD-Room1 test** (20-23 December 2021) has only **3 occupied slots out of 1,046**. It was the end of the semester and the lecture room was almost unused. The room stays in training; its test result is reported but flagged (5.6.7).
# - ROBOD Rooms 1-3 have no data from 2 October to 8 December, so their validation and test days are December days after a two-month gap (visible in the timeline).
# - Aalto: the training days are from 2024 to March 2025; the validation and test days (October-November 2025) come after the room renovation. The Aalto test is therefore also a test under changed conditions.
# - OU44: only 79 recorded days per room spread over one year. The test days (24 December 2018 to 22 February 2019, 12 days) include the Christmas break, so the timetable differs from the spring and autumn training days.
# - Munich: the dates are placeholders (day numbers from the files). Munich-OfficeB was recorded for only 20 days, so its test part is 3 days (852 slots).
# - The occupied share moves between the parts (ROBOD: 51.3% in train, 35.0% in test). The models have to cope with this change, as they would in a real building.

# ### 5.2.4 Preprocessing inside pipelines
# 
# - A scikit-learn `Pipeline` chains the preprocessing steps and the model. Calling `pipeline.fit(X_train, y_train)` fits the scaler **on the training rows only**; `pipeline.predict(X_test)` then applies the same, already-fitted scaling to the test rows. Nothing is learned from validation or test data.
# - This is the same idea as `make_pipeline(StandardScaler(), KNeighborsClassifier())` from Lab 16. `Pipeline([("scaler", ...), ("model", ...)])` does the same, but gives the steps names, so they can be read later (for example `pipeline.named_steps["model"].coef_` in 5.8).
# - **StandardScaler** turns each feature into `z = (x - mean) / std`, where mean and std come from the training rows.
# 
# | Model | Scaling? | Why |
# |---|---|---|
# | Logistic Regression | yes | the penalty on coefficients (regularisation) treats all features equally only if they are on the same scale; also helps the solver converge |
# | KNN | yes | distances: without scaling, CO₂ (hundreds of ppm) would dominate temperature (a few °C) |
# | MLP | yes | gradient-based training is slow and unstable when inputs have very different scales |
# | Decision Tree | no | it splits on one feature at a time with thresholds (`co2 <= 612`); rescaling does not change which split is best |
# | Gaussian Naive Bayes | no | it estimates a mean and variance per feature and class; rescaling changes them in the same way, so predictions stay the same |
# 
# The small demonstration below fits a scaler on the UCI training rows and shows that the test rows are transformed with the **training** mean and standard deviation, so test values are not exactly mean 0 and std 1.

# In[105]:


uci_rows = model_data[model_data["dataset"] == "UCI"]
uci_train = uci_rows[uci_rows["split"] == "train"]
uci_test = uci_rows[uci_rows["split"] == "test"]
demo_scaler = StandardScaler()
demo_scaler.fit(uci_train[["co2", "temperature"]])                 # learns mean and std from TRAIN only
print("Means learned from train:", demo_scaler.mean_.round(1), "| std:", np.sqrt(demo_scaler.var_).round(2))
scaled_test = demo_scaler.transform(uci_test[["co2", "temperature"]])
print("Test after scaling: mean", scaled_test.mean(axis=0).round(2), "| std", scaled_test.std(axis=0).round(2))


# ### 5.2.5 Class imbalance
# 
# The share of occupied slots differs strongly between rooms and parts (split table above: from about 5% in Aalborg-C to over 60% in ROBOD-Room4).
# - With few occupied slots, a model can reach high **accuracy** by always predicting "empty". That is why accuracy is not the main metric (5.5).
# - **Treatment tested:** `class_weight="balanced"` for Logistic Regression and the Decision Tree. It gives the rarer class a larger weight in the training loss, so mistakes on occupied slots cost more. Whether it helps is decided on the validation data, as one more hyperparameter (5.4).
# - KNN, Naive Bayes and MLP in scikit-learn have no class-weight option; they are used without it.
# - **Not used: oversampling or SMOTE.** SMOTE creates synthetic rows between neighbours; for time series it produces sensor combinations that never happened and breaks the time order. Resampling is never applied to validation or test data.

# In[106]:


balance = model_data.groupby(["dataset", "split"])[TARGET].mean().unstack()[["train", "validation", "test"]]
balance = (balance.loc[DATASETS] * 100).round(1)
balance.columns = ["train occupied (%)", "validation occupied (%)", "test occupied (%)"]
balance


# ## 5.3 Model Selection
# 
# Two **baselines** set the bar that a real model has to beat, and five **algorithms** from the course are compared under identical conditions (same rows, same split, same tuning budget, same metrics).
# 
# ### Baseline A: majority class
# Predicts the most frequent class of the training data for every slot. It shows what can be reached without learning anything. In most rooms the majority class is "empty", so its recall and F1 for "occupied" are 0.
# 
# ### Baseline B: hour-of-day schedule
# For each combination of (weekday or weekend, hour of the day), the training data give the share of occupied slots, for example "weekday, 10:00-10:59: 78% occupied". A new slot gets that share as its probability and is predicted "occupied" if the share is at least a cut-off (for example 50%).
# - The cut-off (50% above) is the baseline's only setting, so it is tuned on the validation days like the models' hyperparameters (values 0.05 to 0.70). This matters in rooms that are occupied less than half of every hour (Aalborg): with a fixed 50% they would never be predicted occupied, and the baseline would look worse than it is.
# - It uses no sensor at all, only the clock. Part I showed that occupancy, light and CO₂ all follow the working day, so a sensor model could look good just because it has learned the schedule.
# - If a sensor model does not beat this baseline, the sensors add nothing beyond the timetable (RQ4).
# - Only training data are used to build the table, so no future information enters.
# 
# ### The five algorithms
# 
# | Model | Idea | Strengths | Weaknesses | Tuned hyperparameters | Scaling |
# |---|---|---|---|---|---|
# | **Logistic Regression** | weighted sum of the features passed through the sigmoid: P(occupied) = 1 / (1 + e^-(b0 + b1·x1 + ... )) | simple, fast, probabilities, coefficients are interpretable (sign and size) | only a linear boundary in the features | C (inverse regularisation strength, L2 penalty), class_weight | yes |
# | **Decision Tree** | a sequence of yes/no questions (`co2 <= 612?`) chosen to make the groups as pure as possible (Gini impurity) | readable rules, non-linear, handles interactions, no scaling | overfits when deep; unstable (small data changes -> different tree) | max_depth, min_samples_leaf, class_weight | no |
# | **K-Nearest Neighbours** | finds the k most similar training slots (Euclidean distance) and takes their majority vote | no training step, flexible boundary | slow prediction on large data; sensitive to scaling and irrelevant features | n_neighbors (k), weights (uniform or by distance) | yes |
# | **Gaussian Naive Bayes** | Bayes' rule, assuming each feature is normally distributed within each class and the features are independent given the class | very fast, probabilities, works with little data | the independence assumption is false here (temperature, humidity and CO₂ are correlated), so probabilities are often too extreme | var_smoothing | no |
# | **MLP (neural network)** | layers of neurons; each neuron computes a weighted sum + ReLU activation; trained by backpropagation | learns complex non-linear patterns | needs scaling and tuning; a "black box"; slowest to train | hidden_layer_sizes, alpha (L2 penalty); early stopping | yes |
# 
# **Not used as main models:** Linear Regression (wrong task type, 5.1), and Random Forest, SVM and Gradient Boosting (outside the course topics; adding them would only lengthen the comparison).
# 
# **Computational characteristics.** Logistic Regression and Naive Bayes train in well under a second even on 200,000 rows. A tree is also fast. KNN has no training cost, but every prediction compares the new slot with all training slots. The MLP is the slowest to train. Measured times are in 5.6.1.

# In[107]:


MODEL_NAMES = ["Logistic Regression", "Decision Tree", "KNN", "Gaussian Naive Bayes", "MLP"]
NEEDS_SCALING = {"Logistic Regression": True, "Decision Tree": False, "KNN": True, "Gaussian Naive Bayes": False, "MLP": True}

def make_model(model_name, params):
    # Build a fresh pipeline: [StandardScaler] -> classifier, with the given hyperparameters
    if model_name == "Logistic Regression":
        classifier = LogisticRegression(C=params["C"], class_weight=params["class_weight"], max_iter=2000)
    elif model_name == "Decision Tree":
        classifier = DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                            class_weight=params["class_weight"], random_state=SEED)
    elif model_name == "KNN":
        classifier = KNeighborsClassifier(n_neighbors=params["n_neighbors"], weights=params["weights"])
    elif model_name == "Gaussian Naive Bayes":
        classifier = GaussianNB(var_smoothing=params["var_smoothing"])
    else:
        classifier = MLPClassifier(hidden_layer_sizes=params["hidden_layer_sizes"], alpha=params["alpha"],
                                   early_stopping=True, max_iter=300, random_state=SEED)
    if NEEDS_SCALING[model_name]:
        return Pipeline([("scaler", StandardScaler()), ("model", classifier)])
    return Pipeline([("model", classifier)])

make_model("KNN", {"n_neighbors": 15, "weights": "uniform"})


# In[108]:


# Small hyperparameter grids (a few important values per model, simplest settings first)
GRIDS = {"Logistic Regression": [], "Decision Tree": [], "KNN": [], "Gaussian Naive Bayes": [], "MLP": []}
for C in [0.01, 0.1, 1, 10]:
    for class_weight in [None, "balanced"]:
        GRIDS["Logistic Regression"].append({"C": C, "class_weight": class_weight})
for max_depth in [3, 5, 8, 12]:
    for min_samples_leaf in [20, 100]:
        for class_weight in [None, "balanced"]:
            GRIDS["Decision Tree"].append({"max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
                                           "class_weight": class_weight})
for n_neighbors in [5, 15, 51]:
    for weights in ["uniform", "distance"]:
        GRIDS["KNN"].append({"n_neighbors": n_neighbors, "weights": weights})
for var_smoothing in [1e-9, 1e-6, 1e-3]:
    GRIDS["Gaussian Naive Bayes"].append({"var_smoothing": var_smoothing})
for hidden_layer_sizes in [(8,), (16, 8)]:
    for alpha in [0.0001, 0.01]:
        GRIDS["MLP"].append({"hidden_layer_sizes": hidden_layer_sizes, "alpha": alpha})

print({name: len(grid) for name, grid in GRIDS.items()}, "settings per model")


# ## 5.4 Model Training
# 
# **Procedure, the same for every dataset, feature set and model**
# 1. **Tuning:** for every setting in the grid, fit the pipeline on the **training** rows and compute F1 (occupied class) on the **validation** rows. Keep the setting with the highest validation F1. On a tie, the earlier (simpler) setting is kept.
# 2. **Final fit:** refit the chosen setting on **training + validation** rows. These are the most recent data before the test period, which matters for time series.
# 3. **Test:** predict the **test** rows once and compute the metrics (5.5). Test results are never used to choose anything.
# 
# **Why F1 for tuning?** In most rooms occupied slots are the minority. Accuracy would reward a model that predicts "empty" too often. F1 combines precision and recall for the occupied class, so it rewards finding occupied slots without too many false alarms.
# 
# **One model per dataset.** All rooms of a dataset are trained together (their training days), and the room is **not** an input. Rooms of different datasets are never mixed. Results are reported per dataset and per room (5.6.7).
# 
# **MLP early stopping.** The MLP holds out a random 10% of its training rows internally to decide when to stop. This only controls the number of training rounds; validation and test rows are never used.

# In[109]:


def evaluate(y_true, y_pred, y_prob):
    # All metrics for one set of predictions. Metrics that need both classes are NaN when only one class is present.
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    both_classes = len(np.unique(y_true)) == 2
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {"n": len(y_true), "occupied (%)": round(y_true.mean() * 100, 1),
              "accuracy": accuracy_score(y_true, y_pred),
              "precision": precision_score(y_true, y_pred, zero_division=0),
              "recall": recall_score(y_true, y_pred, zero_division=0),
              "F1": f1_score(y_true, y_pred, zero_division=0),
              "balanced accuracy": np.nan, "ROC-AUC": np.nan, "PR-AUC": np.nan,
              "TN": tn, "FP": fp, "FN": fn, "TP": tp}
    if both_classes:
        result["balanced accuracy"] = balanced_accuracy_score(y_true, y_pred)
        result["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        result["PR-AUC"] = average_precision_score(y_true, y_prob)
    return result

def get_parts(rows):
    # Split the rows of one dataset into train, validation, test and train+validation
    train = rows[rows["split"] == "train"]
    validation = rows[rows["split"] == "validation"]
    test = rows[rows["split"] == "test"]
    train_validation = rows[rows["split"] != "test"]
    return train, validation, test, train_validation


# In[110]:


def tune_and_test(rows, features, model_name):
    # Steps 1-3 above for one dataset (rows), one feature list and one algorithm
    train, validation, test, train_validation = get_parts(rows)

    # 1) Tuning on the validation rows
    best_params = None
    best_f1 = -1
    for params in GRIDS[model_name]:
        model = make_model(model_name, params)
        model.fit(train[features], train[TARGET])
        validation_f1 = f1_score(validation[TARGET], model.predict(validation[features]), zero_division=0)
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_params = params

    # 2) Final fit on train + validation with the chosen setting
    final_model = make_model(model_name, best_params)
    start = time.time()
    final_model.fit(train_validation[features], train_validation[TARGET])
    fit_seconds = time.time() - start

    # 3) One prediction of the test rows
    start = time.time()
    test_pred = final_model.predict(test[features])
    test_prob = final_model.predict_proba(test[features])[:, 1]
    predict_seconds = time.time() - start

    result = {"model": model_name, "features": ", ".join(features), "best params": str(best_params), "params": best_params,
              "validation F1": best_f1, "fit time (s)": fit_seconds,
              "predict time per 1,000 rows (ms)": predict_seconds / len(test) * 1000 * 1000}
    result.update(evaluate(test[TARGET], test_pred, test_prob))
    return result, final_model, test_prob


# **Link to `GridSearchCV` (labs).** `GridSearchCV` normally uses k-fold cross-validation, which mixes past and future days in its folds. With `PredefinedSplit` it can be told to use exactly one fold: our training rows for fitting and our validation rows for scoring. The cell below checks, for one case (UCI, Decision Tree, ENV), that it picks the same setting as the loop in `tune_and_test`. The loop is kept in the notebook because every step is visible.

# In[111]:


from sklearn.model_selection import GridSearchCV, PredefinedSplit

uci_rows = model_data[model_data["dataset"] == "UCI"]
fit_and_validation = uci_rows[uci_rows["split"] != "test"]
fold = np.where(fit_and_validation["split"] == "validation", 0, -1)      # -1 = always used for fitting, 0 = validation fold
grid = {"model__max_depth": [3, 5, 8, 12], "model__min_samples_leaf": [20, 100], "model__class_weight": [None, "balanced"]}
search = GridSearchCV(make_model("Decision Tree", GRIDS["Decision Tree"][0]), grid, scoring="f1",
                      cv=PredefinedSplit(fold), refit=False)
search.fit(fit_and_validation[["temperature", "humidity", "light_log", "co2"]], fit_and_validation[TARGET])
print("GridSearchCV best setting:", search.best_params_, "| validation F1:", round(search.best_score_, 3))


# In[112]:


def majority_baseline(rows):
    # Baseline A: the most frequent class of the training data, for every slot
    train, validation, test, train_validation = get_parts(rows)
    validation_class = int(train[TARGET].mean() >= 0.5)
    validation_f1 = f1_score(validation[TARGET], np.full(len(validation), validation_class), zero_division=0)
    share = train_validation[TARGET].mean()
    test_pred = np.full(len(test), int(share >= 0.5))
    test_prob = np.full(len(test), share)
    result = {"model": "Baseline A: majority class", "features": "none", "best params": "", "params": None,
              "validation F1": validation_f1, "fit time (s)": 0.0, "predict time per 1,000 rows (ms)": 0.0}
    result.update(evaluate(test[TARGET], test_pred, test_prob))
    return result, test_prob

def fit_hour_table(train_rows):
    # Baseline B: share of occupied slots for each (is_weekend, hour) in the training rows
    table = train_rows.groupby(["is_weekend", "hour"])[TARGET].mean().rename("hour_prob").reset_index()
    return table, train_rows[TARGET].mean()

def predict_hour_table(table, overall_share, new_rows):
    # Look up each slot's (is_weekend, hour); combinations never seen in training get the overall share
    merged = new_rows[["is_weekend", "hour"]].merge(table, on=["is_weekend", "hour"], how="left")
    probability = merged["hour_prob"].fillna(overall_share).to_numpy()
    return (probability >= 0.5).astype(int), probability

HOUR_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

def hour_baseline(rows):
    # The cut-off probability is the baseline's only setting. It is chosen on the validation rows, like the
    # hyperparameters of the models; otherwise a room that is occupied < 50% of every hour would never be predicted occupied.
    train, validation, test, train_validation = get_parts(rows)
    table, share = fit_hour_table(train)
    validation_pred, validation_prob = predict_hour_table(table, share, validation)
    best_threshold = 0.5
    best_f1 = -1
    for threshold in HOUR_THRESHOLDS:
        f1 = f1_score(validation[TARGET], (validation_prob >= threshold).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    table, share = fit_hour_table(train_validation)                      # refit on train + validation, like the models
    start = time.time()
    test_pred, test_prob = predict_hour_table(table, share, test)
    test_pred = (test_prob >= best_threshold).astype(int)
    predict_seconds = time.time() - start
    result = {"model": "Baseline B: hour of day", "features": "hour, is_weekend",
              "best params": str({"threshold": best_threshold}), "params": {"threshold": best_threshold},
              "validation F1": best_f1,
              "fit time (s)": 0.0, "predict time per 1,000 rows (ms)": predict_seconds / len(test) * 1000 * 1000}
    result.update(evaluate(test[TARGET], test_pred, test_prob))
    return result, test_prob

# Example: the UCI hour table learned from training rows (weekday hours only, first rows)
example_table, example_share = fit_hour_table(model_data[(model_data["dataset"] == "UCI") & (model_data["split"] == "train")])
example_table[example_table["is_weekend"] == 0].iloc[6:12]


# ### 5.4.1 Training and tuning the main comparison (feature set ENV)
# 
# The main algorithm comparison uses the **ENV** feature set: the four basic sensors (temperature, humidity, light_log, CO₂), or those that a dataset measures. These are exactly the four readings that a user can type into the demonstration (section 6). The other feature sets follow in 5.6.

# In[113]:


all_results = []           # one row per (dataset, feature set, model): the main results table
test_probabilities = {}    # (dataset, feature set, model) -> test probabilities, for ROC curves and room analysis
fitted_models = {}         # (dataset, feature set, model) -> final fitted pipeline

def run_and_store(dataset_name, set_name, model_name, rows):
    if model_name == "Baseline A: majority class":
        result, probability = majority_baseline(rows)
        model = None
    elif model_name == "Baseline B: hour of day":
        result, probability = hour_baseline(rows)
        model = None
    else:
        result, model, probability = tune_and_test(rows, features_for(set_name, dataset_name), model_name)
    result["dataset"] = dataset_name
    result["feature set"] = set_name
    all_results.append(result)
    test_probabilities[(dataset_name, set_name, result["model"])] = probability
    fitted_models[(dataset_name, set_name, result["model"])] = model
    return result

start_all = time.time()
for dataset_name in DATASETS:
    rows = model_data[model_data["dataset"] == dataset_name]
    run_and_store(dataset_name, "TIME", "Baseline A: majority class", rows)
    run_and_store(dataset_name, "TIME", "Baseline B: hour of day", rows)
    for model_name in MODEL_NAMES:
        result = run_and_store(dataset_name, "ENV", model_name, rows)
        print(f"{dataset_name:8s} {model_name:22s} chosen: {result['best params']:70s} validation F1 = {result['validation F1']:.3f}")
print(f"Time: {time.time() - start_all:.0f} s")


# In[114]:


# Chosen hyperparameters per dataset (ENV feature set)
results_table = pd.DataFrame(all_results)
chosen = results_table[(results_table["feature set"] == "ENV")].pivot(index="model", columns="dataset", values="best params")
chosen = chosen[DATASETS].loc[MODEL_NAMES]
chosen.to_csv(TABLES / "54_chosen_hyperparameters_ENV.csv")
chosen


# **What the tuning shows**
# - Settings differ between datasets: for example the Decision Tree chose depth 3 for UCI and Munich but depth 12 for ROBOD. A single fixed setting would not suit all buildings, which supports tuning per dataset.
# - `class_weight="balanced"` was chosen only where it helped on validation (Logistic Regression for ROBOD, Graz and OU44, the tree for Graz). It is not always better.
# - Logistic Regression chose C = 10 (weakest regularisation in the grid) in UCI, ROBOD and Aalborg, but C = 0.01 (strongest) in Aalto, OU44 and Munich. With noisier labels or less data, a simpler model generalised better to the validation days.
# - On UCI, KNN (validation F1 0.420) and the MLP (0.534) did poorly on the validation days (Friday to Sunday, only 99 occupied slots). This is a warning that small validation sets give noisy choices.

# ## 5.5 Model Evaluation
# 
# **What the four outcomes mean here**
# 
# | | Predicted empty (0) | Predicted occupied (1) |
# |---|---|---|
# | **Actually empty (0)** | TN: empty room correctly detected | FP: false alarm, a building would heat, ventilate or light an empty room (wasted energy) |
# | **Actually occupied (1)** | FN: missed occupant, a building could switch off ventilation or light while people are inside (comfort and air-quality problem) | TP: occupied room correctly detected |
# 
# **Metrics used**
# - **Accuracy** = (TP + TN) / all. Misleading when one class dominates (Aalborg-C is 95% empty).
# - **Precision** = TP / (TP + FP): of the slots predicted occupied, how many really were.
# - **Recall** = TP / (TP + FN): of the occupied slots, how many were found. A false negative is usually the more serious error for occupants (stale air, lights going off), so recall gets special attention.
# - **F1** = 2 · precision · recall / (precision + recall): one number that is high only if both are high. **Main metric.**
# - **Balanced accuracy** = (recall of occupied + recall of empty) / 2. Not fooled by imbalance; 0.5 = chance. **Second main metric.**
# - **ROC-AUC**: probability that a random occupied slot gets a higher score than a random empty slot (threshold-free; 0.5 = chance). Only defined when both classes are present in the test rows.
# - **PR-AUC** (average precision): area under the precision-recall curve; more informative than ROC-AUC when occupied slots are rare.
# - The decision threshold is **0.5** for all models. A threshold chosen on the validation data is tested only for the final model (Appendix E).

# In[115]:


results_table = pd.DataFrame(all_results)
show_columns = ["dataset", "model", "n", "occupied (%)", "accuracy", "precision", "recall", "F1", "balanced accuracy",
                "ROC-AUC", "PR-AUC", "FP", "FN"]
main_comparison = results_table[results_table["feature set"].isin(["ENV", "TIME"])][show_columns].copy()
main_comparison["dataset"] = pd.Categorical(main_comparison["dataset"], categories=DATASETS, ordered=True)
main_comparison = main_comparison.sort_values(["dataset"], kind="stable").reset_index(drop=True)
main_comparison.to_csv(TABLES / "55_test_results_ENV.csv", index=False)
main_comparison.round(3)


# In[116]:


# The model with the highest VALIDATION F1 in each dataset (ENV set) -> used for the plots below.
# Chosen on validation, not on test, so the plots do not cherry-pick test results.
env_models = results_table[(results_table["feature set"] == "ENV") & (results_table["model"].isin(MODEL_NAMES))]
best_on_validation = {}
for dataset_name in DATASETS:
    rows = env_models[env_models["dataset"] == dataset_name]
    best_on_validation[dataset_name] = rows.loc[rows["validation F1"].idxmax(), "model"]
best_on_validation


# In[117]:


fig, axes = make_panels(len(DATASETS), n_columns=4, width=5.4, height=4.4)
for ax, dataset_name in zip(axes, DATASETS):
    model_name = best_on_validation[dataset_name]
    row = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]
    matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}\n({matrix[i, j] / matrix.sum() * 100:.1f}%)", ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred. empty", "pred. occupied"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["empty", "occupied"])
    ax.set_title(f"{dataset_name}: {model_name}\nF1 = {row['F1']:.2f}, n = {row['n']:,}", fontsize=10)
plt.suptitle("Test confusion matrices, ENV features, model with the best validation F1", y=1.01)
plt.tight_layout()
save_figure("55_confusion_matrices")
plt.show()


# In[118]:


fig, axes = make_panels(len(DATASETS), n_columns=4, width=5.4, height=4.4)
for ax, dataset_name in zip(axes, DATASETS):
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    for model_name in ["Baseline B: hour of day"] + MODEL_NAMES:
        set_name = "TIME" if model_name.startswith("Baseline") else "ENV"
        probability = test_probabilities[(dataset_name, set_name, model_name)]
        fpr, tpr, thresholds = roc_curve(test_rows[TARGET], probability)
        auc = roc_auc_score(test_rows[TARGET], probability)
        style = "--" if model_name.startswith("Baseline") else "-"
        ax.plot(fpr, tpr, style, label=f"{model_name.replace('Baseline B: ', '')} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color="grey", linewidth=0.8)
    ax.set_title(dataset_name)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
plt.suptitle("ROC curves on the test days (ENV features; dashed = hour-of-day baseline); AUC in brackets", y=1.01)
plt.tight_layout()
save_figure("55_roc_curves")
plt.show()


# **What the test results show (ENV features)**
# - Every algorithm beats the majority-class baseline in every dataset (F1 0 in five datasets, because "empty" is the majority class; in Aalto and OU44 "occupied" is the majority, so the baseline gets F1 0.779 and 0.689).
# - The sensor models also beat the **hour-of-day baseline** in UCI (best F1 0.995 vs 0.928), ROBOD (0.899 vs 0.722), Aalborg (0.775 vs 0.609), Graz (0.875 vs 0.746) and Munich (0.925 vs 0.721). In Aalto, F1 of the models (0.836-0.850) is only a little above the baseline (0.779), because 63.8% of the Aalto test slots are occupied; balanced accuracy shows the real gap (0.705-0.765 vs 0.501).
# - **OU44 is the exception:** no algorithm beats the hour-of-day baseline on all test slots (F1 0.723-0.737 vs 0.748; balanced accuracy 0.702-0.733 vs 0.741). The OU44 rooms follow the lecture timetable closely, and some labels are doubtful (night counts, Part I). 5.6.5 shows that the sensors still add a little inside working hours.
# - **UCI is almost solved** (F1 0.99 for four algorithms), as in the original UCI paper. Only the MLP fails there (F1 0.696, 193 false positives): with 2,551 training rows and a short, weekday-only test period, the small network learned an unstable boundary.
# - **Performance depends more on the dataset than on the algorithm.** Within a dataset the best four algorithms are usually within 0.04 F1 of each other, but between datasets the best F1 ranges from 0.737 (OU44) to 0.995 (UCI).
# - ROC-AUC stays high (0.93-1.00) in the five office datasets (UCI, ROBOD, Aalborg, Graz, Munich), even where F1 is lower: the models rank the slots well, but in Aalborg the classes overlap so much at the 0.5 threshold that precision suffers (about 1,800 to 2,200 false positives, depending on the algorithm). In OU44, ROC-AUC is only 0.75-0.77: there the sensors separate the classes much less well.

# ## 5.6 Model Comparison
# 
# All comparisons are made **inside each dataset**, on the same test days and the same rows. No score is pooled over datasets, because a pooled number would be dominated by Aalborg (about 66% of all rows) and would mix different labelling methods.
# 
# ### 5.6.1 Algorithms on the ENV feature set

# In[119]:


env_and_baselines = results_table[results_table["feature set"].isin(["ENV", "TIME"])]
order = ["Baseline A: majority class", "Baseline B: hour of day"] + MODEL_NAMES
f1_table = env_and_baselines.pivot(index="model", columns="dataset", values="F1").loc[order, DATASETS]
ba_table = env_and_baselines.pivot(index="model", columns="dataset", values="balanced accuracy").loc[order, DATASETS]
f1_table.round(3).to_csv(TABLES / "56_f1_ENV.csv")
ba_table.round(3).to_csv(TABLES / "56_balanced_accuracy_ENV.csv")
print("Test F1 (occupied class), ENV features:")
f1_table.round(3)


# In[120]:


print("Test balanced accuracy, ENV features:")
ba_table.round(3)


# In[121]:


fig, axes = plt.subplots(1, 2, figsize=(22, 4.8))
bar_width = 0.11
model_colors = ["#bbbbbb", "#777777", "#257de0", "#00b894", "#f2a600", "#6a4ce2", "#f47230"]
for ax, table, title in [(axes[0], f1_table, "Test F1 (occupied)"), (axes[1], ba_table, "Test balanced accuracy")]:
    positions = np.arange(len(DATASETS))
    for index, model_name in enumerate(order):
        ax.bar(positions + (index - 3) * bar_width, table.loc[model_name], width=bar_width,
               color=model_colors[index], label=model_name)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{name}\n({ROLE[name]})" for name in DATASETS], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[1].axhline(0.5, color="black", linewidth=0.8, linestyle=":")
axes[0].legend(fontsize=8, ncol=2, loc="lower left")
plt.tight_layout()
save_figure("56_model_comparison_ENV")
plt.show()


# ### 5.6.2 Stability over time
# 
# A good model should not depend on one lucky test period. For each algorithm (ENV features, the hyperparameters chosen in 5.4), the train + validation days of every room are re-split into three **expanding windows**:
# 
# | Window | Trained on (share of the room's train + validation days) | Evaluated on |
# |---|---|---|
# | 1 | first 50% | days 50-65% |
# | 2 | first 65% | days 65-80% |
# | 3 | first 80% | days 80-100% |
# 
# The mean and the standard deviation of the three F1 values measure how stable the model is over time. Test days are not used. A window with fewer than 30 occupied slots (for example a weekend) gives no reliable F1 and is left out (NaN).

# In[122]:


# Position of each train/validation day inside its room: 0 = first day, close to 1 = last validation day (test rows: NaN)
model_data["day_position"] = np.nan
for room in model_data["room"].unique():
    in_room = (model_data["room"] == room) & (model_data["split"] != "test")
    days = model_data.loc[in_room, "time"].dt.normalize()
    unique_days = sorted(days.unique())
    day_number = days.map({day: number for number, day in enumerate(unique_days)})
    model_data.loc[in_room, "day_position"] = day_number / len(unique_days)

def stability_f1(rows, features, model_name, params):
    # F1 on three expanding time windows inside the train + validation days
    scores = []
    for cut, end in [(0.50, 0.65), (0.65, 0.80), (0.80, 1.01)]:
        fit_rows = rows[rows["day_position"] < cut]
        eval_rows = rows[(rows["day_position"] >= cut) & (rows["day_position"] < end)]
        if eval_rows[TARGET].sum() < 30:
            scores.append(np.nan)                     # too few occupied slots for a reliable F1
            continue
        model = make_model(model_name, params)
        model.fit(fit_rows[features], fit_rows[TARGET])
        scores.append(f1_score(eval_rows[TARGET], model.predict(eval_rows[features]), zero_division=0))
    return scores

stability_rows = []
for dataset_name in DATASETS:
    rows = model_data[model_data["dataset"] == dataset_name]
    for model_name in MODEL_NAMES:
        chosen_row = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]
        scores = stability_f1(rows, features_for("ENV", dataset_name), model_name, chosen_row["params"])
        stability_rows.append({"dataset": dataset_name, "model": model_name, "F1 window 1": scores[0],
                               "F1 window 2": scores[1], "F1 window 3": scores[2],
                               "mean F1": np.nanmean(scores), "std F1": np.nanstd(scores)})
stability = pd.DataFrame(stability_rows)
stability.to_csv(TABLES / "56_stability_windows.csv", index=False)
stability.pivot(index="model", columns="dataset", values="std F1").loc[MODEL_NAMES, DATASETS].round(3)


# **Stability.** Over the three time windows, the Decision Tree has the lowest or second-lowest standard deviation of F1 in all seven datasets (0.007-0.039; OU44 0.015, Munich 0.028). The MLP is very unstable on the small Aalto data (std 0.368: in some windows it predicted almost everything as one class), and Naive Bayes on Aalborg (0.109). This is one reason why the MLP and Naive Bayes are not selected in 5.7, even where their test scores are close.

# ### 5.6.3 Experiments A and B: single sensors versus sensor fusion
# 
# Every feature set is run with all five algorithms, with the same procedure as in 5.4. For each dataset and feature set, the table reports the algorithm with the **highest validation F1** and its test results. Choosing on validation (not on test) keeps the comparison honest. A feature set that needs a sensor the dataset does not measure is left blank.

# In[123]:


start_all = time.time()
for dataset_name in DATASETS:
    rows = model_data[model_data["dataset"] == dataset_name]
    for set_name in SINGLE_SETS + FUSION_SETS + ["ENV + derived + TIME"]:
        if set_name == "ENV" or features_for(set_name, dataset_name) is None:
            continue                                   # ENV is already done; missing sensors are skipped
        for model_name in MODEL_NAMES:
            run_and_store(dataset_name, set_name, model_name, rows)
    print(f"{dataset_name} done after {time.time() - start_all:.0f} s")
results_table = pd.DataFrame(all_results)
results_table.drop(columns="params").to_csv(TABLES / "56_all_results.csv", index=False)
print("Model runs:", len(results_table))


# In[124]:


def best_by_validation(table):
    # For each (dataset, feature set): the row of the algorithm with the highest validation F1
    rows = []
    for (dataset_name, set_name), group in table.groupby(["dataset", "feature set"]):
        rows.append(group.loc[group["validation F1"].idxmax()])
    return pd.DataFrame(rows).reset_index(drop=True)

model_results = results_table[results_table["model"].isin(MODEL_NAMES)]
best_per_set = best_by_validation(model_results)
experiment_sets = SINGLE_SETS + FUSION_SETS + ["ENV + derived + TIME"]
fusion_f1 = best_per_set.pivot(index="feature set", columns="dataset", values="F1").reindex(index=experiment_sets, columns=DATASETS)
fusion_model = best_per_set.pivot(index="feature set", columns="dataset", values="model").reindex(index=experiment_sets, columns=DATASETS)
fusion_ba = best_per_set.pivot(index="feature set", columns="dataset", values="balanced accuracy").reindex(index=experiment_sets, columns=DATASETS)
fusion_f1.round(3).to_csv(TABLES / "56_fusion_f1.csv")
fusion_ba.round(3).to_csv(TABLES / "56_fusion_balanced_accuracy.csv")
fusion_model.to_csv(TABLES / "56_fusion_chosen_model.csv")
print("Test F1 of the algorithm chosen on validation:")
fusion_f1.round(3)


# In[125]:


print("Algorithm chosen on validation for each feature set:")
fusion_model.fillna("not measured")


# In[126]:


short_name = {"Logistic Regression": "LR", "Decision Tree": "DT", "KNN": "KNN", "Gaussian Naive Bayes": "NB", "MLP": "MLP"}
fig, axes = plt.subplots(1, 2, figsize=(20, 5.8))
for ax, table, title in [(axes[0], fusion_f1, "Test F1 (occupied)"), (axes[1], fusion_ba, "Test balanced accuracy")]:
    image = ax.imshow(table.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            if pd.isna(value):
                ax.text(j, i, "not\nmeasured", ha="center", va="center", fontsize=7, color="grey")
            else:
                ax.text(j, i, f"{value:.2f}\n{short_name[fusion_model.iloc[i, j]]}", ha="center", va="center", fontsize=7,
                        color="white" if value < 0.6 else "black")
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS)
    ax.set_yticks(range(len(experiment_sets)))
    ax.set_yticklabels(experiment_sets)
    ax.axhline(len(SINGLE_SETS) - 0.5, color="white", linewidth=2)
    ax.axhline(len(SINGLE_SETS) + len(FUSION_SETS) - 0.5, color="white", linewidth=2)
    ax.set_title(title)
    plt.colorbar(image, ax=ax, fraction=0.03)
plt.suptitle("Experiments A (single sensors, top) and B (sensor fusion, middle); bottom row adds time features", y=1.01)
plt.tight_layout()
save_figure("56_fusion_heatmap")
plt.show()


# **What experiments A and B show**
# - **Light is the strongest single sensor** wherever it is measured: test F1 0.993 (UCI), 0.924 (Munich), 0.904 (ROBOD) and 0.854 (Graz). In Aalborg, light alone is weak (0.614) and CO₂ alone is similar (0.591). In OU44, light alone (0.718) is no better than temperature alone (0.721).
# - **CO₂ alone** is moderate (0.49-0.76) in the office datasets and best in Aalto (0.849), the only dataset without light, where CO₂ is the main signal. In Munich, the **change of CO₂** over 15 minutes (0.852) works much better than the CO₂ level (0.500): probably because the offices are ventilated through windows (the files record window opening), so the level depends on the window, while it rises quickly when someone is inside.
# - **Temperature and humidity alone** are weak in most offices (F1 0.01-0.58). They react slowly and depend on weather and HVAC. OU44 is the exception for temperature (0.721): probably because its lecture room and study zones warm up clearly when many people are inside.
# - **Fusion helps where no single sensor is enough.** In Aalborg, CO₂ + light reaches 0.772, far above either alone (0.591 and 0.614). In Graz, CO₂ + light (0.866) and ENV (0.875) are better than light alone (0.854). In OU44, ENV (0.737) is a little better than light alone (0.718). In UCI, ROBOD and Munich, light already does almost everything and adding sensors changes little (UCI 0.993 everywhere; ROBOD ENV 0.896 vs light 0.904; Munich ENV 0.925 vs light 0.924).
# - **Adding time features did not help** on the test days and sometimes hurt (Graz 0.875 -> 0.825, UCI 0.993 -> 0.969, ROBOD 0.906 -> 0.872). Only OU44 (0.724 -> 0.735) and Munich (0.894 -> 0.896) gained slightly. The ROBOD and Graz test periods are in December (holidays, end of semester), when the usual timetable applies less.

# ### 5.6.4 Experiment D: how much does fusion add?
# 
# For each dataset, the **best single sensor** and the **best fusion set** are both chosen by validation F1 (over all algorithms). The table shows their test results and the difference (fusion minus single sensor). Negative FP and FN differences mean fewer errors with fusion.

# In[127]:


fusion_benefit = []
for dataset_name in DATASETS:
    rows = best_per_set[best_per_set["dataset"] == dataset_name]
    single = rows[rows["feature set"].isin(SINGLE_SETS)]
    fused = rows[rows["feature set"].isin(FUSION_SETS)]
    best_single = single.loc[single["validation F1"].idxmax()]
    best_fusion = fused.loc[fused["validation F1"].idxmax()]
    fusion_benefit.append({"dataset": dataset_name,
                           "best single sensor": f"{best_single['feature set']} ({short_name[best_single['model']]})",
                           "best fusion set": f"{best_fusion['feature set']} ({short_name[best_fusion['model']]})",
                           "F1 single": best_single["F1"], "F1 fusion": best_fusion["F1"],
                           "F1 difference": best_fusion["F1"] - best_single["F1"],
                           "bal. acc. difference": best_fusion["balanced accuracy"] - best_single["balanced accuracy"],
                           "recall difference": best_fusion["recall"] - best_single["recall"],
                           "FP difference": int(best_fusion["FP"] - best_single["FP"]),
                           "FN difference": int(best_fusion["FN"] - best_single["FN"]),
                           "test rows": int(best_fusion["n"])})
fusion_benefit = pd.DataFrame(fusion_benefit)
fusion_benefit.to_csv(TABLES / "56_fusion_benefit.csv", index=False)
fusion_benefit.round(3)


# **Experiment D: fusion benefit.**
# - Clear gain in **Aalborg (+0.181 F1)** and **Aalto (+0.119 F1, +0.155 balanced accuracy)**, and a small gain in **Graz (+0.021 F1, +0.031 balanced accuracy, 72 fewer missed occupants)** and **OU44 (+0.019 F1)**. In OU44 the gain comes from 348 fewer missed occupants at the cost of 451 more false alarms, so balanced accuracy even falls (-0.024).
# - **No gain in UCI (0.000), a small loss in ROBOD (-0.008 F1) and in Munich (-0.030 F1)**: the fused ROBOD model makes 117 fewer false alarms but misses 132 more occupied slots. In Munich, validation chose an MLP on ENV + derived features, which misses 109 more occupied slots than light alone.
# - In Aalborg, fusion mainly removes false alarms (5,236 fewer), while it misses 381 more occupied slots.
# - Conclusion for RQ2: sensor fusion is **not** always better. It is valuable when the best single sensor is weak (no light sensor, or light that does not separate occupied from empty), and adds little when light alone already separates the classes.

# ### 5.6.5 Experiment C: time-of-day versus sensors (RQ4)
# 
# Three conditions per dataset: the hour-of-day baseline (no sensors), the sensors alone (ENV + derived) and sensors plus time (ENV + derived + TIME). For the two model conditions, the algorithm with the best validation F1 is used.
# 
# A second test is stricter: it evaluates the same predictions **only on weekday working hours (09:00-16:55)**. Inside these hours the clock says "probably occupied" all the time, so a model can only do better than the schedule if the sensors really react to people.

# In[128]:


# Cut-off of the hour baseline chosen on validation (5.3)
hour_rows = results_table[results_table["model"] == "Baseline B: hour of day"]
hour_threshold = {row["dataset"]: row["params"]["threshold"] for index, row in hour_rows.iterrows()}
print("Hour-baseline cut-off chosen on validation:", hour_threshold)

time_rows = []
for dataset_name in DATASETS:
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    working = ((test_rows["hour"] >= 9) & (test_rows["hour"] <= 16) & (test_rows["is_weekend"] == 0)).to_numpy()
    conditions = {"hour of day only": ("TIME", "Baseline B: hour of day")}
    for set_name in ["ENV + derived", "ENV + derived + TIME"]:
        row = best_per_set[(best_per_set["dataset"] == dataset_name) & (best_per_set["feature set"] == set_name)].iloc[0]
        conditions[set_name] = (set_name, row["model"])
    for condition, (set_name, model_name) in conditions.items():
        probability = test_probabilities[(dataset_name, set_name, model_name)]
        if model_name.startswith("Baseline"):
            prediction = (probability >= hour_threshold[dataset_name]).astype(int)
        else:
            prediction = fitted_models[(dataset_name, set_name, model_name)].predict(test_rows[features_for(set_name, dataset_name)])
        all_slots = evaluate(test_rows[TARGET], prediction, probability)
        work_slots = evaluate(test_rows[TARGET].to_numpy()[working], prediction[working], probability[working])
        time_rows.append({"dataset": dataset_name, "condition": condition, "model": short_name.get(model_name, "hour table"),
                          "F1 (all test slots)": all_slots["F1"], "bal. acc. (all)": all_slots["balanced accuracy"],
                          "ROC-AUC (all)": all_slots["ROC-AUC"],
                          "F1 (weekday 09-17)": work_slots["F1"], "bal. acc. (weekday 09-17)": work_slots["balanced accuracy"],
                          "slots weekday 09-17": work_slots["n"], "occupied % weekday 09-17": work_slots["occupied (%)"]})
time_comparison = pd.DataFrame(time_rows)
time_comparison.to_csv(TABLES / "56_time_vs_sensors.csv", index=False)
time_comparison.round(3)


# In[129]:


fig, axes = plt.subplots(1, 2, figsize=(19, 4.5))
conditions = ["hour of day only", "ENV + derived", "ENV + derived + TIME"]
condition_colors = ["#777777", "#257de0", "#f47230"]
positions = np.arange(len(DATASETS))
for ax, column, title in [(axes[0], "F1 (all test slots)", "All test slots"),
                          (axes[1], "bal. acc. (weekday 09-17)", "Weekday working hours only (balanced accuracy)")]:
    for index, condition in enumerate(conditions):
        values = time_comparison[time_comparison["condition"] == condition].set_index("dataset").loc[DATASETS, column]
        ax.bar(positions + (index - 1) * 0.25, values, width=0.25, color=condition_colors[index], label=condition)
    ax.set_xticks(positions)
    ax.set_xticklabels(DATASETS)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Test F1 (occupied)")
axes[1].set_ylabel("Balanced accuracy")
axes[1].axhline(0.5, color="black", linewidth=0.8, linestyle=":")
axes[0].legend(fontsize=8)
plt.tight_layout()
save_figure("56_time_vs_sensors")
plt.show()


# **What experiment C shows (RQ4)**
# - On all test slots, the hour-of-day schedule is already a strong baseline in the offices (F1 0.61-0.93), because occupancy follows the working day. In OU44 it is even slightly better than the sensor models (F1 0.748 vs 0.724).
# - The decisive test is **weekday working hours**: there the schedule predicts "occupied" for almost every slot and its balanced accuracy falls to **0.500 in ROBOD, Aalborg, Graz and OU44** (no better than chance) and 0.551 in Munich. The sensor models keep a balanced accuracy of **0.770-0.896** there in ROBOD, Aalborg, Graz and Munich (UCI: 1.000 on 197 slots). So the sensors detect actual presence, not just the time of day.
# - **OU44 is the weak case:** within working hours the sensors reach only 0.568 balanced accuracy (baseline 0.500). 84.5% of those slots are labelled occupied, and the labels themselves are doubtful at times (Part I), so the sensors add only a little beyond the timetable there.
# - Adding hour and weekend to the sensors did not clearly improve any dataset's test F1 (Aalborg, Aalto and Munich: about equal; OU44: +0.011; UCI, ROBOD and Graz: lower). Within working hours it even lowered balanced accuracy (UCI 1.000 -> 0.611, ROBOD 0.833 -> 0.715, Graz 0.770 -> 0.645, OU44 0.568 -> 0.530): the models with time features lean on the schedule, which does not hold on the test days.
# - Aalto is the exception: its schedule baseline is useless (ROC-AUC 0.326), because the 2025 test campaign followed a different timetable from the training campaigns.

# ### 5.6.6 Experiment E: ROBOD clock sensitivity (+8 h versus 0 h)
# 
# Part I shifted the ROBOD indoor sensors by +8 h (an evidence-based assumption, not a documented fact). Here the ROBOD table is rebuilt from the five raw files twice, with the **same steps as Part I** (join, valid ranges, 5-minute grid, forward fill up to 15 minutes, features):
# 1. First with +8 h, and compared with the Part I file: it must be identical. This proves the rebuild is correct.
# 2. Then with 0 h (the clock as published).
# 
# Both versions use the **same labelled slots and the same split**: only the sensor values differ, because the labels are not shifted.

# In[130]:


def build_robod(shift_hours):
    # ROBOD rebuilt from the raw files, with the indoor sensors moved by shift_hours (same steps as Part I)
    valid_ranges = {"temperature": (0, 50), "humidity": (0, 100), "light": (0, 100000), "co2": (300, 5000)}
    rooms = []
    for room in range(1, 6):
        raw = pd.read_csv(RAW / "robod" / f"combined_Room{room}.csv")
        raw["time"] = pd.to_datetime(raw["timestamp"].str.replace(" +08:00", "", regex=False))
        labels = raw[["time", "occupant_presence", "baromatic_pressure"]]
        sensors = raw[["time", "air_temperature", "indoor_relative_humidity", "illuminance", "indoor_co2"]].copy()
        sensors["time"] = sensors["time"] + pd.Timedelta(hours=shift_hours)
        room_df = labels.merge(sensors, on="time", how="inner")
        room_df.columns = ["time", "occupancy", "pressure_hpa", "temperature", "humidity", "light", "co2"]
        for sensor, (low, high) in valid_ranges.items():
            room_df.loc[(room_df[sensor] < low) | (room_df[sensor] > high), sensor] = np.nan
        room_df = room_df.set_index("time").resample("5min").mean().reset_index()     # regular 5-minute grid
        fill_columns = ["temperature", "humidity", "light", "co2", "pressure_hpa"]
        room_df[fill_columns] = room_df[fill_columns].ffill(limit=3)                     # at most 15 minutes
        p_saturation = 610.94 * np.exp(17.625 * room_df["temperature"] / (room_df["temperature"] + 243.04))
        p_vapour = room_df["humidity"] / 100 * p_saturation
        room_df["humidity_ratio"] = 0.62198 * p_vapour / (room_df["pressure_hpa"] * 100 - p_vapour)
        room_df["light_log"] = np.log1p(room_df["light"])
        room_df["co2_change_15min"] = room_df["co2"].diff(3)
        room_df["hour"] = room_df["time"].dt.hour
        room_df["is_weekend"] = np.where(room_df["time"].dt.day_of_week >= 5, 1, 0)
        room_df["room"] = f"ROBOD-Room{room}"
        rooms.append(room_df[room_df["occupancy"].notna()])
    return pd.concat(rooms, ignore_index=True)

robod_columns = ["temperature", "humidity", "light_log", "co2", "co2_change_15min", "humidity_ratio", "occupancy"]
robod_shift8 = build_robod(8)
part1_robod = data[data["dataset"] == "ROBOD"]
compare = part1_robod.merge(robod_shift8, on=["room", "time"], suffixes=("_part1", "_rebuilt"))
identical = all(np.allclose(compare[c + "_part1"], compare[c + "_rebuilt"], equal_nan=True) for c in robod_columns)
print("Part I ROBOD rows:", len(part1_robod), "| rebuilt +8 h rows matched:", len(compare), "| identical values:", identical)
robod_shift0 = build_robod(0)
print("Rows with the 0 h clock:", len(robod_shift0))


# In[131]:


# Same slots and same split for both clocks: keep the ROBOD model rows that are complete in BOTH versions
robod_split = model_data.loc[model_data["dataset"] == "ROBOD", ["room", "time", "split", "day_position"]]
robod_needed = features_for("ENV + derived", "ROBOD")
clock_versions = {}
for shift, table in [(8, robod_shift8), (0, robod_shift0)]:
    clock_versions[shift] = robod_split.merge(table, on=["room", "time"], how="inner").dropna(subset=robod_needed)
common_slots = clock_versions[8][["room", "time"]].merge(clock_versions[0][["room", "time"]], on=["room", "time"])
for shift in [8, 0]:
    clock_versions[shift] = clock_versions[shift].merge(common_slots, on=["room", "time"]).sort_values(["room", "time"])
    clock_versions[shift]["dataset"] = "ROBOD"
print("Common labelled ROBOD slots:", len(common_slots))
print("Same labels in both versions:",
      (clock_versions[8][TARGET].to_numpy() == clock_versions[0][TARGET].to_numpy()).all())


# In[132]:


clock_results = []
for shift in [8, 0]:
    for set_name in ["CO2", "Light", "Temperature", "Humidity", "ENV", "ENV + derived"]:
        for model_name in MODEL_NAMES:
            result, model, probability = tune_and_test(clock_versions[shift], features_for(set_name, "ROBOD"), model_name)
            result["clock shift (h)"] = shift
            result["feature set"] = set_name
            clock_results.append(result)
clock_results = pd.DataFrame(clock_results)
clock_best = []
for (shift, set_name), group in clock_results.groupby(["clock shift (h)", "feature set"]):
    clock_best.append(group.loc[group["validation F1"].idxmax()])
clock_best = pd.DataFrame(clock_best)
clock_table = clock_best.pivot(index="feature set", columns="clock shift (h)", values="F1")
clock_table["ROC-AUC +8 h"] = clock_best[clock_best["clock shift (h)"] == 8].set_index("feature set")["ROC-AUC"]
clock_table["ROC-AUC 0 h"] = clock_best[clock_best["clock shift (h)"] == 0].set_index("feature set")["ROC-AUC"]
clock_table["model +8 h"] = clock_best[clock_best["clock shift (h)"] == 8].set_index("feature set")["model"]
clock_table["model 0 h"] = clock_best[clock_best["clock shift (h)"] == 0].set_index("feature set")["model"]
clock_table = clock_table.rename(columns={8: "F1 +8 h", 0: "F1 0 h"})
clock_table = clock_table.loc[["CO2", "Light", "Temperature", "Humidity", "ENV", "ENV + derived"]]
clock_table["F1 difference (+8 h minus 0 h)"] = clock_table["F1 +8 h"] - clock_table["F1 0 h"]
clock_results.drop(columns="params").to_csv(TABLES / "56_robod_clock_all_results.csv", index=False)
clock_table.to_csv(TABLES / "56_robod_clock_sensitivity.csv")
clock_table.round(3)


# **What experiment E shows**
# - The rebuild with +8 h is identical to the Part I table (47,520 rows), so both versions are built in the same way, and both use the same 47,272 labelled slots and labels.
# - With the published clock (0 h), every model gets much worse: ENV F1 **0.542 instead of 0.896**, light alone 0.564 instead of 0.904, ROC-AUC of ENV 0.700 instead of 0.957.
# - Only temperature alone does better at 0 h (0.523 vs 0.258). Temperature reacts to the building's daily cooling cycle, which matches the labels at the published clock. This one exception does not change the overall picture.
# - **Conclusion:** the ROBOD results depend strongly on the clock assumption, and the data support +8 h. With 0 h, the main conclusions about light and fusion would not hold for ROBOD. The assumption remains a documented limitation.

# ### 5.6.7 Experiment F: rooms (RQ3)
# 
# Each dataset's model (ENV features, algorithm with the best validation F1) is evaluated separately on every room's test days, next to the hour-of-day baseline. Rooms with fewer than 30 occupied test slots are flagged: their recall and F1 rest on too few positive cases to be trusted.

# In[133]:


room_rows = []
for dataset_name in DATASETS:
    model_name = best_on_validation[dataset_name]
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    model_prob = test_probabilities[(dataset_name, "ENV", model_name)]
    model_pred = fitted_models[(dataset_name, "ENV", model_name)].predict(test_rows[features_for("ENV", dataset_name)])
    hour_prob = test_probabilities[(dataset_name, "TIME", "Baseline B: hour of day")]
    for room in sorted(test_rows["room"].unique()):
        in_room = (test_rows["room"] == room).to_numpy()
        model_metrics = evaluate(test_rows[TARGET].to_numpy()[in_room], model_pred[in_room], model_prob[in_room])
        hour_metrics = evaluate(test_rows[TARGET].to_numpy()[in_room], (hour_prob[in_room] >= hour_threshold[dataset_name]).astype(int), hour_prob[in_room])
        room_rows.append({"dataset": dataset_name, "room": room, "model": short_name[model_name],
                          "test slots": model_metrics["n"], "occupied slots": model_metrics["TP"] + model_metrics["FN"],
                          "F1": model_metrics["F1"], "balanced accuracy": model_metrics["balanced accuracy"],
                          "recall": model_metrics["recall"], "precision": model_metrics["precision"],
                          "ROC-AUC": model_metrics["ROC-AUC"], "F1 hour baseline": hour_metrics["F1"],
                          "reliable": "yes" if model_metrics["TP"] + model_metrics["FN"] >= 30 else "NO (< 30 occupied)"})
room_results = pd.DataFrame(room_rows)
room_results.to_csv(TABLES / "56_room_results.csv", index=False)
room_results.round(3)


# In[134]:


fig, ax = plt.subplots(figsize=(18, 4.5))
positions = np.arange(len(room_results))
ax.bar(positions - 0.2, room_results["F1"], width=0.4, color=[COLORS[name] for name in room_results["dataset"]], label="sensor model (ENV)")
ax.bar(positions + 0.2, room_results["F1 hour baseline"], width=0.4, color="#bbbbbb", label="hour-of-day baseline")
for position, reliable in zip(positions, room_results["reliable"]):
    if reliable != "yes":
        ax.text(position, 0.03, "unreliable", rotation=90, ha="center", va="bottom", fontsize=8)
ax.set_xticks(positions)
ax.set_xticklabels(room_results["room"], rotation=45, ha="right")
ax.set_ylabel("Test F1 (occupied)")
ax.set_ylim(0, 1)
ax.set_title("Test F1 per room: the dataset's ENV model (coloured) vs the hour-of-day baseline (grey)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_figure("56_room_results")
plt.show()


# **What experiment F shows (RQ3)**
# - Performance varies **between rooms of the same building**: ROBOD from F1 0.745 (Room2, lecture room) to 0.939 (Room4, office); Aalborg from 0.576 (Aalborg-B) to 0.827 (Aalborg-A); Graz-A 0.918 vs Graz-B 0.730; Munich-OfficeA 0.953 vs Munich-OfficeB 0.855; OU44 0.706-0.752.
# - Rooms with a low occupied share have lower F1 (Aalborg-B 8.6% and Aalborg-C 5.3% occupied in test), even though their balanced accuracy stays high (0.878 and 0.836). With few occupied slots, every false alarm costs much precision.
# - The sensor model beats the hour-of-day baseline in most rooms, but **not in all**: in OU44-Room2 (0.746 vs 0.750), OU44-Room3 (0.752 vs 0.803) and Munich-OfficeB (0.855 vs 0.892) the timetable alone is as good or better. Munich-OfficeB has only 3 test days, so this comparison rests on few days.
# - **ROBOD-Room1 cannot be evaluated reliably**: 3 occupied test slots, F1 0.133. This number is reported but must not be interpreted.

# ### 5.6.8 Training characteristics

# In[135]:


timing = env_models.groupby("model").agg(fit_time_s_mean=("fit time (s)", "mean"), fit_time_s_max=("fit time (s)", "max"),
                                         predict_ms_per_1000=("predict time per 1,000 rows (ms)", "mean")).loc[MODEL_NAMES]
timing["scaling required"] = ["yes" if NEEDS_SCALING[name] else "no" for name in MODEL_NAMES]
timing["chosen settings (UCI / ROBOD / Graz)"] = [" | ".join(chosen.loc[name, ["UCI", "ROBOD", "Graz"]]) for name in MODEL_NAMES]
timing.to_csv(TABLES / "56_training_characteristics.csv")
timing.round(3)


# **Summary of the comparison**
# - **Predictive performance:** the Decision Tree and the MLP are at or near the top in most datasets; Logistic Regression and Naive Bayes are close in UCI, Graz and Munich; KNN is in between. In OU44 all algorithms are within 0.014 F1 of each other.
# - **Generalisation and stability:** the tree is the most stable over time (5.6.2); the MLP collapsed on UCI's test days and on small Aalto windows.
# - **Cost:** all models train in under 4 seconds per dataset. KNN is the slowest to predict (about 15 ms per 1,000 rows, 10 to 15 times the others), because it compares each new slot with all training slots.
# - **Interpretability:** Logistic Regression and the tree can be explained directly; KNN and the MLP cannot.
# - **Why the best model differs between buildings:** the sensors (no light in Aalto, no humidity in Aalborg), the room types (lecture rooms vs offices), the amount of data (1,571 Aalto training rows vs over 200,000 in Aalborg) and the labelling methods (photos, cameras, manual image labels, occupants' own entries) all differ. A threshold-type model such as a tree fits rooms where light separates the classes sharply; smooth models (Logistic Regression, Naive Bayes) are enough where the classes are well separated (UCI).

# ## 5.7 Best Model Selection
# 
# The best model is **not** the one with the highest test accuracy. The decision uses several criteria, and the selection itself uses only information that was available **before** the test days (validation F1, stability, interpretability, cost). Test metrics are shown next to it to report how the choice performed.
# 
# **Selection rule (per dataset, ENV feature set)**
# 1. Keep every algorithm whose validation F1 is within **0.02** of the best validation F1. Differences smaller than this are within the normal variation between time windows (5.6.2), so they are not meaningful.
# 2. Among those, prefer the most **interpretable** model: Logistic Regression or Decision Tree, then Naive Bayes, then KNN or MLP.
# 3. If still tied, prefer the more **stable** model (lower standard deviation of F1 over the time windows), then the higher validation F1.
# 
# **Why the ENV feature set for the final model?** It uses four instantaneous readings, so the demo needs no history of earlier readings and every dataset can use it. Experiment B (5.6.3) shows how much the derived features add on top of it.

# In[136]:


INTERPRETABILITY = {"Logistic Regression": "high (coefficients)", "Decision Tree": "high (rules)",
                    "Gaussian Naive Bayes": "medium (class means)", "KNN": "low (no global model)", "MLP": "low (black box)"}
INTERPRETABILITY_RANK = {"Logistic Regression": 1, "Decision Tree": 1, "Gaussian Naive Bayes": 2, "KNN": 3, "MLP": 3}
TOLERANCE = 0.02

selection_rows = []
final_choice = {}
for dataset_name in DATASETS:
    candidates = env_models[env_models["dataset"] == dataset_name].merge(
        stability[stability["dataset"] == dataset_name][["model", "mean F1", "std F1"]], on="model")
    best_validation = candidates["validation F1"].max()
    candidates["within tolerance"] = candidates["validation F1"] >= best_validation - TOLERANCE
    candidates["interpretability"] = [INTERPRETABILITY[name] for name in candidates["model"]]
    candidates["rank"] = [INTERPRETABILITY_RANK[name] for name in candidates["model"]]
    shortlist = candidates[candidates["within tolerance"]].sort_values(["rank", "std F1", "validation F1"],
                                                                       ascending=[True, True, False])
    final_choice[dataset_name] = shortlist.iloc[0]["model"]
    candidates["selected"] = np.where(candidates["model"] == final_choice[dataset_name], "<== selected", "")
    selection_rows.append(candidates)

selection = pd.concat(selection_rows, ignore_index=True)
selection_columns = ["dataset", "model", "validation F1", "within tolerance", "std F1", "interpretability", "F1", "balanced accuracy",
                     "recall", "precision", "ROC-AUC", "fit time (s)", "selected"]
selection = selection[selection_columns].rename(columns={"F1": "test F1", "balanced accuracy": "test bal. acc.",
                                                         "recall": "test recall", "precision": "test precision",
                                                         "ROC-AUC": "test ROC-AUC", "std F1": "stability (std F1)"})
selection.to_csv(TABLES / "57_model_selection.csv", index=False)
selection.round(3)


# In[137]:


final_summary = selection[selection["selected"] != ""].drop(columns=["selected", "within tolerance"]).reset_index(drop=True)
final_summary["role"] = [ROLE[name] for name in final_summary["dataset"]]
hour_f1 = results_table[results_table["model"] == "Baseline B: hour of day"].set_index("dataset")["F1"]
final_summary["hour baseline test F1"] = [hour_f1[name] for name in final_summary["dataset"]]
final_summary.to_csv(TABLES / "57_final_models.csv", index=False)
final_summary.round(3)


# In[138]:


# classification_report (as in Lab 15) for each final model on its test days
from sklearn.metrics import classification_report
for dataset_name in DATASETS:
    model_name = final_choice[dataset_name]
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    prediction = fitted_models[(dataset_name, "ENV", model_name)].predict(test_rows[features_for("ENV", dataset_name)])
    print(f"===== {dataset_name}: {model_name} =====")
    print(classification_report(test_rows[TARGET], prediction, target_names=["empty", "occupied"], digits=3, zero_division=0))


# **Selected final models.** The rule selects the **Decision Tree in all seven datasets**.
# - In UCI, the tree has the best validation F1 (0.970) and is far more stable than Logistic Regression (std 0.007 vs 0.055), which is also within the tolerance.
# - In ROBOD, Aalborg, Graz, OU44 and Munich, the MLP, KNN, Naive Bayes or Logistic Regression are within 0.02 of the tree on validation, but the tree is more interpretable and similarly or more stable (std 0.015-0.039). On test, the MLP is slightly better in ROBOD (0.899 vs 0.896) and Aalborg (0.775 vs 0.772); these differences are smaller than the variation between time windows and do not justify a black-box model.
# - In Aalto, only the tree is within the tolerance.
# - Final test results: **UCI F1 0.993, ROBOD 0.896, Graz 0.875** (primary); Munich 0.925, Aalborg 0.772 and OU44 0.737 (secondary; OU44 stays below its hour-of-day baseline, 0.748); Aalto 0.845 with balanced accuracy only 0.705 (supplementary, many false alarms).
# - One algorithm is selected everywhere, but it is **seven dataset-specific models** with different depths and thresholds. No single model is claimed to work in every building (see Appendix F).

# ## 5.8 Model Interpretation
# 
# ### 5.8.1 Logistic Regression coefficients
# 
# All features were standardised, so a coefficient is the change in the **log-odds** of "occupied" when the feature rises by one standard deviation (of the training data), with the other features fixed. The odds ratio `exp(coefficient)` says by which factor the odds are multiplied: above 1 = more likely occupied, below 1 = less likely.

# In[139]:


coefficient_rows = []
for dataset_name in DATASETS:
    pipeline = fitted_models[(dataset_name, "ENV", "Logistic Regression")]
    features = features_for("ENV", dataset_name)
    coefficients = pipeline.named_steps["model"].coef_[0]
    for feature, coefficient in zip(features, coefficients):
        coefficient_rows.append({"dataset": dataset_name, "feature": feature, "coefficient": coefficient,
                                 "odds ratio per 1 SD": np.exp(coefficient)})
coefficients = pd.DataFrame(coefficient_rows)
coefficients.to_csv(TABLES / "58_logistic_coefficients.csv", index=False)
coefficients.pivot(index="feature", columns="dataset", values="coefficient").reindex(
    index=["temperature", "humidity", "light_log", "co2"], columns=DATASETS).round(2)


# **Reading the coefficients**
# - **light_log has the largest positive coefficient** in every dataset with light (+1.2 in OU44, +2.3 to +2.8 elsewhere, UCI +17.0). In UCI the classes are almost perfectly separated by light, so the coefficient grows very large (weak regularisation, C = 10).
# - **CO₂ is positive everywhere** (+0.4 in OU44, +0.7 to +1.6 elsewhere): one standard deviation more CO₂ multiplies the odds of "occupied" by about 1.5 to 5.2 (e^0.40 to e^1.64), with the other sensors fixed.
# - Temperature and humidity have small coefficients with **changing signs** (temperature -1.08 in UCI, -0.43 in OU44, +0.13 in Graz, +0.19 in Munich). This agrees with Part I: their link with occupancy depends on the building and the HVAC system, so they are not reliable general signals.

# ### 5.8.2 Decision Tree rules
# 
# The tree of a primary dataset is drawn below (top three levels; the full tree is deeper). Each box shows the question, the Gini impurity, the number of training slots and the class counts. Feature importance of a tree = how much each feature reduced the impurity over all its splits.

# In[140]:


tree_dataset = "Graz"
tree_pipeline = fitted_models[(tree_dataset, "ENV", "Decision Tree")]
tree = tree_pipeline.named_steps["model"]
tree_features = features_for("ENV", tree_dataset)
fig, ax = plt.subplots(figsize=(20, 7))
plot_tree(tree, feature_names=tree_features, class_names=["empty", "occupied"], max_depth=3, filled=True,
          impurity=True, fontsize=8, ax=ax)
ax.set_title(f"{tree_dataset} Decision Tree (depth {tree.get_depth()}, top 3 levels shown)")
save_figure("58_decision_tree_graz")
plt.show()
print(export_text(tree, feature_names=tree_features, max_depth=2))


# In[141]:


tree_importance = {}
for dataset_name in DATASETS:
    tree = fitted_models[(dataset_name, "ENV", "Decision Tree")].named_steps["model"]
    tree_importance[dataset_name] = pd.Series(tree.feature_importances_, index=features_for("ENV", dataset_name))
tree_importance = pd.DataFrame(tree_importance).reindex(index=["temperature", "humidity", "light_log", "co2"], columns=DATASETS)
tree_importance.round(3)


# ### 5.8.3 Permutation importance of the final models
# 
# Permutation importance works for **every** algorithm, including KNN and the MLP, whose internal weights cannot be read as feature importance. For one feature at a time, its values in the test rows are shuffled randomly, which breaks its link with occupancy. The drop in F1 shows how much the model relies on that feature. A drop near 0 means the model does not need it (possibly because another, correlated feature carries the same information).
# 
# To keep the run time short, 5,000 randomly chosen test rows per dataset are used (all rows if fewer), with 5 repetitions.

# In[142]:


importance_rows = []
for dataset_name in DATASETS:
    model_name = final_choice[dataset_name]
    pipeline = fitted_models[(dataset_name, "ENV", model_name)]
    features = features_for("ENV", dataset_name)
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    if len(test_rows) > 5000:
        test_rows = test_rows.sample(n=5000, random_state=SEED)
    importance = permutation_importance(pipeline, test_rows[features], test_rows[TARGET], scoring="f1",
                                        n_repeats=5, random_state=SEED)
    for feature, mean, std in zip(features, importance.importances_mean, importance.importances_std):
        importance_rows.append({"dataset": dataset_name, "model": model_name, "feature": feature,
                                "F1 drop (mean)": mean, "F1 drop (std)": std})
permutation_table = pd.DataFrame(importance_rows)
permutation_table.to_csv(TABLES / "58_permutation_importance.csv", index=False)
permutation_pivot = permutation_table.pivot(index="feature", columns="dataset", values="F1 drop (mean)").reindex(
    index=["temperature", "humidity", "light_log", "co2"], columns=DATASETS)
permutation_pivot.round(3)


# In[143]:


# Compare with the Part I Spearman correlations (absolute values): correlation is NOT the same as importance
spearman_file = PART1_TABLES / "35_spearman_with_occupancy.csv"
if spearman_file.exists():
    spearman = pd.read_csv(spearman_file, index_col=0)
    spearman_abs = spearman.T.reindex(index=["temperature", "humidity", "light_log", "co2"], columns=DATASETS).abs()
else:
    spearman_abs = None
    print("Part I table not found; run Part I to create", spearman_file)

fig, axes = make_panels(len(DATASETS), n_columns=4, width=5.4, height=3.8)
for ax, dataset_name in zip(axes, DATASETS):
    values = permutation_pivot[dataset_name]
    positions = np.arange(len(values))
    ax.barh(positions - 0.2, values.fillna(0), height=0.4, color=COLORS[dataset_name], label="permutation importance (F1 drop)")
    if spearman_abs is not None:
        ax.barh(positions + 0.2, spearman_abs[dataset_name].fillna(0), height=0.4, color="#bbbbbb", label="|Spearman ρ| (Part I)")
    for position, value in zip(positions, values):
        if pd.isna(value):
            ax.text(0.01, position, "not measured", va="center", fontsize=8, color="grey")
    ax.set_yticks(positions)
    ax.set_yticklabels(values.index)
    ax.set_title(f"{dataset_name}: {short_name[final_choice[dataset_name]]}")
    ax.grid(axis="x", alpha=0.3)
axes[0].legend(fontsize=7, loc="lower right")
plt.suptitle("What the final models rely on (coloured) vs the Part I correlation with occupancy (grey)", y=1.01)
plt.tight_layout()
save_figure("58_permutation_importance")
plt.show()


# **What the final models rely on**
# - Shuffling **light_log** costs the most F1 everywhere it is measured (0.44-0.66, OU44 only 0.20). Light is the main signal, as Part I's correlations suggested.
# - **CO₂ is the second signal** and the main one where light is missing or weak: Aalborg (0.364), Graz (0.218), Aalto (0.122).
# - In UCI and Munich, the tree uses only light (the other features have importance 0.000): with depth 3 it does not need more.
# - ROBOD is the only dataset where **all four sensors** clearly matter (temperature 0.085, humidity 0.102, CO₂ 0.068), which fits its deeper tree (depth 12). In OU44 all features matter little (temperature 0.016, CO₂ 0.030): no sensor separates the OU44 labels well.
# - **Correlation is not importance:** in UCI, temperature (Spearman ρ = 0.57) and CO₂ (ρ = 0.54) are clearly correlated with occupancy in Part I, but have zero importance in the final tree, because light (ρ = 0.83) already carries the same information. In ROBOD, humidity is negatively correlated (ρ = -0.30), and the tree still uses it (0.102): for a tree, the direction of a relationship does not matter, only whether a split helps.

# ### 5.8.4 Where do the final models make mistakes?
# 
# Two questions: at which hours do errors happen, and are they concentrated around **transitions** (a person arriving or leaving)? CO₂ and temperature react with a delay of several minutes, so errors right after a change of the label are expected even from a good sensor model.

# In[144]:


error_rows = []
fig, axes = make_panels(len(DATASETS), n_columns=4, width=5.4, height=3.8)
for ax, dataset_name in zip(axes, DATASETS):
    model_name = final_choice[dataset_name]
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")].copy()
    test_rows["prediction"] = fitted_models[(dataset_name, "ENV", model_name)].predict(test_rows[features_for("ENV", dataset_name)])
    test_rows["false positive"] = (test_rows["prediction"] == 1) & (test_rows[TARGET] == 0)
    test_rows["false negative"] = (test_rows["prediction"] == 0) & (test_rows[TARGET] == 1)

    # A slot is 'near a transition' if the label changes within 15 minutes before or after it (same room)
    test_rows["near transition"] = False
    for room in test_rows["room"].unique():
        room_rows = test_rows[test_rows["room"] == room].sort_values("time_key")
        labels = room_rows[TARGET]
        change = labels != labels.shift(1)
        change.iloc[0] = False
        near = change.copy()
        for step in [1, 2, 3]:
            near = near | change.shift(step, fill_value=False) | change.shift(-step, fill_value=False)
        test_rows.loc[room_rows.index, "near transition"] = near

    errors = test_rows["false positive"] | test_rows["false negative"]
    error_rows.append({"dataset": dataset_name, "model": model_name, "errors": int(errors.sum()),
                       "false positives": int(test_rows["false positive"].sum()),
                       "false negatives": int(test_rows["false negative"].sum()),
                       "slots near a transition (%)": round(test_rows["near transition"].mean() * 100, 1),
                       "errors near a transition (%)": round(test_rows.loc[errors, "near transition"].mean() * 100, 1)})
    by_hour = test_rows.groupby("hour")[["false positive", "false negative"]].mean() * 100
    ax.plot(by_hour.index, by_hour["false positive"], marker="o", markersize=3, color=EMPTY_COLOR, label="false positive")
    ax.plot(by_hour.index, by_hour["false negative"], marker="o", markersize=3, color=OCCUPIED_COLOR, label="false negative")
    ax.set_title(f"{dataset_name}: {short_name[model_name]}")
    ax.set_xlabel("Hour of day")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("% of the test slots in that hour")
axes[0].legend(fontsize=8)
plt.suptitle("Errors of the final models by hour of day (test days)", y=1.01)
plt.tight_layout()
save_figure("58_errors_by_hour")
plt.show()
error_table = pd.DataFrame(error_rows)
error_table.to_csv(TABLES / "58_error_analysis.csv", index=False)
error_table


# **Where the errors are**
# - Most errors occur **around arrivals and departures**: in Aalborg, Graz and Aalto, 64-69% of the errors fall within 15 minutes of a label change, although in Aalborg and Graz only 10-12% of the slots are near a change (Aalto: 40%, its campaigns change often). In Munich it is 52% (14% of slots). CO₂ and temperature need time to rise and fall, and light can stay on briefly after people leave.
# - **OU44 is different:** only 19% of its errors are near a label change. Its errors are spread over whole periods, which fits the doubtful labels found in Part I (people counted while the room is dark and CO₂ does not rise).
# - **False positives dominate** in every dataset except UCI (for example Graz 250 false positives vs 32 false negatives, OU44 979 vs 739; UCI has only 3 errors). The models tend to keep a room "occupied" a little too long. For a building this is the safer error (comfort is kept), at the cost of some wasted energy.
# - By hour, errors concentrate in the working day and at its edges (morning and late afternoon); nights are almost error-free.

# ### 5.8.5 How the other algorithms can be interpreted
# 
# - **KNN** has no global formula. A prediction is explained by its neighbours: "the 15 most similar training slots (in scaled temperature, humidity, light and CO₂) were mostly occupied". Scaling matters, because the distance would otherwise be dominated by CO₂. A small k follows noise; a large k smooths the boundary.
# - **Gaussian Naive Bayes** computes P(occupied | x) ∝ P(occupied) · Π P(x_i | occupied), with a normal distribution per feature and class. Its class means can be read directly (for example the mean CO₂ when occupied). The independence assumption is clearly violated (temperature and humidity are correlated, Part I 3.5), which makes its probabilities overconfident, even when its classifications are good.
# - **MLP**: each hidden neuron combines all inputs with weights and a ReLU; the output neuron gives the probability. Its weights do not map to single features, so only model-agnostic tools such as permutation importance (5.8.3) are meaningful.

# In[145]:


nb_rows = []
for dataset_name in ["UCI", "ROBOD", "Graz"]:
    nb_model = fitted_models[(dataset_name, "ENV", "Gaussian Naive Bayes")].named_steps["model"]
    for class_index, class_name in enumerate(["empty", "occupied"]):
        row = {"dataset": dataset_name, "class": class_name, "prior": nb_model.class_prior_[class_index]}
        for feature, mean in zip(features_for("ENV", dataset_name), nb_model.theta_[class_index]):
            row[f"mean {feature}"] = mean
        nb_rows.append(row)
print("Gaussian Naive Bayes: class priors and class means learned from train + validation")
pd.DataFrame(nb_rows).round(2)


# ## 5.9 One Universal Model for Any Room (RQ5)
# 
# The seven final models of 5.7 are **dataset-specific**: to use them, one has to say which dataset (building) a room belongs to. For a new room, that question has no answer. The goal of this section is **one model** that takes the four sensor readings of any room and answers "occupied" or "empty", with no dataset to choose.
# 
# **Plan (each step is explained below)**
# 1. Keep only the **strong** datasets: weak labels would teach the model wrong answers.
# 2. Use the four sensors that all strong datasets measure (the same four readings as the demo in section 6).
# 3. Pool the datasets with **equal weight** (the same number of rows from each).
# 4. Test with **leave-one-building-out**: the model is always tested on a building that was not in its training data.
# 5. Tune and choose the algorithm on validation days only, with the same rule as 5.7.
# 6. Refit the chosen model on all strong datasets and save it (6.5); the website uses this one model.
# 
# ### 5.9.1 Which datasets are strong enough?
# 
# **Rule (fixed before training the universal model).** A dataset is used to train the universal model only if its own final model (5.7) is good on its test days:
# - **test F1 ≥ 0.80**: the model finds most occupied slots without many false alarms;
# - **balanced accuracy ≥ 0.75**: F1 alone can look good when a test period is mostly occupied, so the empty class must also be recognised;
# - **test F1 higher than the hour-of-day baseline**: otherwise the sensors add nothing beyond the timetable (RQ4).
# 
# **Why remove weak datasets?** If the best model that is trained *inside* a dataset cannot separate occupied from empty slots, the problem is usually in the data (doubtful labels, missing sensors), not in the algorithm (Part I, 3.5.2 and 3.6). Pooling such rows would add noise to the universal model and would make its results harder to interpret.
# 
# **Limitation of the rule:** it uses the test results of 5.7. These are the documented, final results of each dataset, so the decision is transparent and reproducible; but it means the strong datasets were chosen knowing their own test scores. The universal model itself is still tuned on validation days only and tested on buildings it has not seen (5.9.3).

# In[146]:


MIN_F1 = 0.80
MIN_BALANCED_ACCURACY = 0.75

strength = final_summary[["dataset", "model", "test F1", "test bal. acc.", "hour baseline test F1"]].copy()
strength["F1 >= 0.80"] = strength["test F1"] >= MIN_F1
strength["bal. acc. >= 0.75"] = strength["test bal. acc."] >= MIN_BALANCED_ACCURACY
strength["beats hour baseline"] = strength["test F1"] > strength["hour baseline test F1"]
strength["strong"] = strength["F1 >= 0.80"] & strength["bal. acc. >= 0.75"] & strength["beats hour baseline"]
strength["sensors measured"] = [", ".join(features_for("ENV", name)) for name in strength["dataset"]]

STRONG_DATASETS = list(strength.loc[strength["strong"], "dataset"])
WEAK_DATASETS = list(strength.loc[~strength["strong"], "dataset"])
print("Strong (used for the universal model):", ", ".join(STRONG_DATASETS))
print("Weak (left out):", ", ".join(WEAK_DATASETS))
strength.to_csv(TABLES / "59_dataset_strength.csv", index=False)
strength.round(3)


# **Result of the rule**
# - **Strong: UCI, ROBOD, Graz and Munich** (test F1 0.875-0.993, balanced accuracy 0.926-0.994, all far above the hour baseline).
# - **Left out: Aalborg, Aalto and OU44.**
#   - **Aalborg** (F1 0.772): 43% of its labels are missing and its labels are the least stable (Part I, 3.5.2); it has no humidity sensor.
#   - **Aalto** (F1 0.845, but balanced accuracy only 0.705): many false alarms; small laboratory campaigns, renovated between training and test; no light sensor.
#   - **OU44** (F1 0.737): below its own hour-of-day baseline (0.748); its camera counts show people at night in dark rooms (Part I, 3.5.6).
# - The seven dataset-specific models and their results (5.1-5.8) are **not changed**: the weak datasets are only left out of the universal model.
# - A useful side effect: all four strong datasets measure **all four sensors** (temperature, humidity, light and CO₂), so the universal model can use all of them.
# 
# ### 5.9.2 Features, pooling and per-room normalisation
# 
# **Features: the ENV set** (temperature, humidity, light_log, CO₂).
# - These are the four readings a user types into the demo (6.4) and the website, so the model needs **no history** of earlier readings.
# - `co2_change_15min` is left out for the same reason: the user would have to give the CO₂ value from 15 minutes earlier as well.
# - Time features are left out: occupancy schedules differ between countries and building types, and two datasets have doubtful clocks (ROBOD +8 h, Munich without dates).
# 
# **Equal weight for every building.** At most **5,000 random rows per dataset** are used for training (with a fixed random seed). Without this, the dataset with the most rows (ROBOD) would decide most of the splits and coefficients, and the model would mainly learn one building.
# 
# **Option tested: per-room normalisation.** CO₂ and temperature levels depend on the room (room size, ventilation, outdoor air, heating). A common idea is to describe each reading **relative to its own room**:
# - `co2_rise` = CO₂ minus the room's typical "empty" level (its 5th percentile on the **training** days),
# - `temperature_shift` = temperature minus the room's median temperature on the **training** days.
# 
# Both levels come from training days only, so no validation or test information is used. The disadvantage is practical: for a **new** room these levels are unknown until the room has been measured for some days, so a user could not just type four readings. The experiment below checks whether the normalisation is worth this price.

# In[147]:


UNIVERSAL_FEATURES = ["temperature", "humidity", "light_log", "co2"]                 # raw readings (as typed by a user)
NORMALISED_FEATURES = ["temperature_shift", "humidity", "light_log", "co2_rise"]    # relative to the room's own levels
VERSIONS = {"raw readings": UNIVERSAL_FEATURES, "per-room normalised": NORMALISED_FEATURES}
ROWS_PER_DATASET = 5000

universal_data = model_data[model_data["dataset"].isin(STRONG_DATASETS)].copy()

# Per-room levels, learned from each room's TRAINING days only
training_days = universal_data[universal_data["split"] == "train"]
room_empty_co2 = training_days.groupby("room")["co2"].quantile(0.05)
room_median_temperature = training_days.groupby("room")["temperature"].median()
universal_data["co2_rise"] = universal_data["co2"] - universal_data["room"].map(room_empty_co2)
universal_data["temperature_shift"] = universal_data["temperature"] - universal_data["room"].map(room_median_temperature)

def pooled_rows(dataset_names, parts):
    # Rows of several datasets together: at most ROWS_PER_DATASET random rows from each one (equal weight)
    pooled = []
    for name in dataset_names:
        rows = universal_data[(universal_data["dataset"] == name) & (universal_data["split"].isin(parts))]
        if len(rows) > ROWS_PER_DATASET:
            rows = rows.sample(n=ROWS_PER_DATASET, random_state=SEED)
        pooled.append(rows)
    return pd.concat(pooled, ignore_index=True)

print("Rows per strong dataset (train + validation):")
print(universal_data[universal_data["split"] != "test"].groupby("dataset").size().loc[STRONG_DATASETS])
print("Missing values in the universal features:", int(universal_data[UNIVERSAL_FEATURES + NORMALISED_FEATURES].isna().sum().sum()))


# ### 5.9.3 Leave-one-building-out: tuning and test
# 
# **Why leave-one-building-out?** The models of 5.1-5.8 were tested on later days of rooms they had already seen. A model "for any room" must work in a building it has **never** seen. So, for each strong dataset in turn (the **held-out building**):
# 1. the model is trained on the **other three** datasets only,
# 2. it is scored on the held-out building.
# 
# **Tuning (validation days only).** For every algorithm and every setting of the grids in 5.3: train on the **training** days of the other three datasets, compute F1 on the **validation** days of the held-out building, and average over the four held-out buildings. The setting with the best **mean validation F1** is kept for each algorithm and each feature version.
# 
# **Test (once).** With the chosen setting: train on the **train + validation** days of the other three datasets and predict the **test** days of the held-out building (the same test rows as its own model in 5.5).

# In[148]:


# Step 1: tuning with the validation days of the held-out building
start_all = time.time()
universal_tuning = []
for version, features in VERSIONS.items():
    training_pools = {}                                   # the same random rows for every setting -> fair comparison
    for held_out in STRONG_DATASETS:
        others = [name for name in STRONG_DATASETS if name != held_out]
        training_pools[held_out] = pooled_rows(others, ["train"])
    for model_name in MODEL_NAMES:
        for params in GRIDS[model_name]:
            scores = []
            for held_out in STRONG_DATASETS:
                pool = training_pools[held_out]
                validation = universal_data[(universal_data["dataset"] == held_out) & (universal_data["split"] == "validation")]
                model = make_model(model_name, params)
                model.fit(pool[features], pool[TARGET])
                scores.append(f1_score(validation[TARGET], model.predict(validation[features]), zero_division=0))
            universal_tuning.append({"version": version, "model": model_name, "params": params, "best params": str(params),
                                     "mean validation F1": np.mean(scores)})
print(f"Tuning time: {time.time() - start_all:.0f} s")
universal_tuning = pd.DataFrame(universal_tuning)

# The best setting for every (version, algorithm); on a tie the first (simplest) setting is kept
universal_choice = []
for (version, model_name), group in universal_tuning.groupby(["version", "model"], sort=False):
    universal_choice.append(group.loc[group["mean validation F1"].idxmax()])
universal_choice = pd.DataFrame(universal_choice).reset_index(drop=True)
universal_choice[["version", "model", "best params", "mean validation F1"]].round(3)


# In[149]:


# Step 2: the test. Train on train + validation days of the OTHER three datasets, predict the held-out test days.
universal_results = []
for index, choice in universal_choice.iterrows():
    features = VERSIONS[choice["version"]]
    for held_out in STRONG_DATASETS:
        others = [name for name in STRONG_DATASETS if name != held_out]
        pool = pooled_rows(others, ["train", "validation"])
        test_rows = universal_data[(universal_data["dataset"] == held_out) & (universal_data["split"] == "test")]
        model = make_model(choice["model"], choice["params"])
        model.fit(pool[features], pool[TARGET])
        result = evaluate(test_rows[TARGET], model.predict(test_rows[features]), model.predict_proba(test_rows[features])[:, 1])
        universal_results.append({"version": choice["version"], "model": choice["model"], "held-out building": held_out,
                                  "trained on": ", ".join(others), "test rows": result["n"],
                                  "F1": result["F1"], "balanced accuracy": result["balanced accuracy"],
                                  "recall": result["recall"], "precision": result["precision"], "ROC-AUC": result["ROC-AUC"]})
universal_results = pd.DataFrame(universal_results)
universal_results.to_csv(TABLES / "59_universal_all_results.csv", index=False)

# One line per (version, algorithm): mean over the four held-out buildings
universal_summary = universal_results.groupby(["version", "model"], sort=False).agg(
    mean_test_F1=("F1", "mean"), worst_building_F1=("F1", "min"),
    mean_balanced_accuracy=("balanced accuracy", "mean")).reset_index()
universal_summary = universal_summary.merge(universal_choice[["version", "model", "best params", "mean validation F1"]],
                                            on=["version", "model"])
universal_summary.to_csv(TABLES / "59_universal_summary.csv", index=False)
universal_summary.round(3)


# In[150]:


# Test F1 per held-out building: rows = algorithm and version, columns = building
f1_by_building = universal_results.pivot_table(index=["version", "model"], columns="held-out building", values="F1", sort=False)
f1_by_building = f1_by_building[STRONG_DATASETS]
f1_by_building.round(3)


# ### 5.9.4 Choosing the universal model
# 
# **Which feature version?** The deployed model must work with the **raw readings**: for a new room the per-room levels are not known, so the normalised version could only be used after measuring the room for several days. It would only be worth this price if it were clearly better. The tables above show that it is not: for Logistic Regression the two versions are equal (mean validation F1 0.810 vs 0.808); only the black-box MLP and KNN gain from it. So the **raw-readings** version is used.
# 
# **Which algorithm?** The rule of 5.7 is applied again, with the mean leave-one-building-out validation F1 in place of the validation F1 of one dataset:
# 1. shortlist every algorithm within **0.02** of the best mean validation F1,
# 2. among them, take the most **interpretable** one (Logistic Regression or Decision Tree, then Naive Bayes, then KNN or MLP),
# 3. if still tied, take the one with the higher mean validation F1.

# In[151]:


raw_choice = universal_choice[universal_choice["version"] == "raw readings"].copy()
raw_choice["interpretability rank"] = [INTERPRETABILITY_RANK[name] for name in raw_choice["model"]]
best_mean_validation = raw_choice["mean validation F1"].max()
raw_choice["within 0.02"] = raw_choice["mean validation F1"] >= best_mean_validation - TOLERANCE
shortlist = raw_choice[raw_choice["within 0.02"]].sort_values(["interpretability rank", "mean validation F1"],
                                                              ascending=[True, False])
universal_model_name = shortlist.iloc[0]["model"]
universal_params = shortlist.iloc[0]["params"]
print("Universal model:", universal_model_name, universal_params)
print(f"Mean validation F1 (leave-one-building-out): {shortlist.iloc[0]['mean validation F1']:.3f}")
raw_choice[["model", "best params", "mean validation F1", "within 0.02", "interpretability rank"]].round(3)


# In[152]:


# The universal model (building NOT seen) next to each building's own model from 5.7 (building seen) and the hour baseline
own_f1 = final_summary.set_index("dataset")["test F1"]
comparison_rows = []
for held_out in STRONG_DATASETS:
    universal_row = universal_results[(universal_results["version"] == "raw readings")
                                      & (universal_results["model"] == universal_model_name)
                                      & (universal_results["held-out building"] == held_out)].iloc[0]
    comparison_rows.append({"building": held_out, "test rows": universal_row["test rows"],
                            "own model (building seen)": own_f1[held_out],
                            "universal model (building NOT seen)": universal_row["F1"],
                            "difference": universal_row["F1"] - own_f1[held_out],
                            "universal balanced accuracy": universal_row["balanced accuracy"],
                            "hour baseline": hour_f1[held_out]})
universal_comparison = pd.DataFrame(comparison_rows)
universal_comparison.to_csv(TABLES / "59_universal_vs_own_models.csv", index=False)
print("Mean test F1 - own models:", round(universal_comparison["own model (building seen)"].mean(), 3),
      "| universal model on unseen buildings:", round(universal_comparison["universal model (building NOT seen)"].mean(), 3))
universal_comparison.round(3)


# In[153]:


fig, ax = plt.subplots(figsize=(11, 4.5))
positions = np.arange(len(STRONG_DATASETS))
bars = [("own model (building seen)", "#257de0"), ("universal model (building NOT seen)", "#f47230"), ("hour baseline", "#bbbbbb")]
for index, (column, colour) in enumerate(bars):
    ax.bar(positions + (index - 1) * 0.27, universal_comparison[column], width=0.27, color=colour, label=column)
ax.set_xticks(positions)
ax.set_xticklabels(STRONG_DATASETS)
ax.set_ylabel("Test F1 (occupied)")
ax.set_ylim(0, 1.05)
ax.set_title(f"5.9: one universal model ({universal_model_name}) tested on a building it has never seen")
ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_figure("59_universal_model")
plt.show()


# **What the universal model can and cannot do (RQ5)**
# 
# - **One model works in buildings it has never seen.** The universal Logistic Regression (temperature, humidity, light and CO₂, no dataset to choose) reaches a mean test F1 of **0.861** on the four held-out buildings (mean balanced accuracy 0.927), against **0.922** for the buildings' own models, which had seen earlier days of the same rooms [Computed].
# - **Building by building:** UCI 0.980 (own model 0.993), ROBOD 0.905 (own 0.896, the universal model is even slightly better), Graz 0.847 (own 0.875), Munich 0.713 (own 0.925). Every result is above the building's hour-of-day baseline, except Munich, where it is equal (0.713 vs 0.721) [Computed].
# - **Why Munich is the hardest:** the model finds almost every occupied slot (recall 0.997) but raises many false alarms (precision 0.555). Its ranking is still good (ROC-AUC 0.949), so the problem is the cut-off: the Munich offices are more humid than UCI and Graz (median about 38% vs 27-32%), and some empty slots have light, which pushes them over 0.5. A model that has never seen Munich cannot know where this building's cut-off should be; Munich's own model can (0.925).
# - **Algorithms:** Logistic Regression has the best mean validation F1 (0.808) and is the only algorithm within 0.02 of it, so the rule selects it; it is also the best on the test buildings (0.861). The Decision Tree (0.816) and especially KNN (0.735) and the MLP (0.733) transfer worse: they learn sharp, building-specific thresholds and regions (ROBOD: tree 0.667, MLP 0.436). A smooth linear boundary generalises better to a new building. This is the opposite of 5.7, where the tree was best **inside** each building.
# - **Per-room normalisation is not worth it.** For Logistic Regression it changes nothing (0.858 vs 0.861 test, 0.810 vs 0.808 validation). It helps the MLP (0.874) and KNN (0.843), but these are black boxes, and every new room would first need several days of measurements to learn its levels. The raw-readings version is kept, so a user can type four readings and get an answer at once.
# - **Light is necessary.** All strong datasets have a light sensor, and the model depends mostly on it (5.9.5). CO₂ alone transfers badly between buildings, because the CO₂ level of an occupied room depends on room size, number of people and ventilation (Part I, 3.5.4 and 3.5.8). So the website needs all four readings, including light.
# - **Answer to RQ5:** yes, one model trained on four strong datasets detects occupancy in an unseen building with F1 0.71-0.98 (mean 0.86), only 0.06 below dedicated models on average. It is the model used by the website. For the highest accuracy in a known building, its own model (5.7) is still better.

# ### 5.9.5 Interpreting the universal model
# 
# The chosen model is interpreted in the same way as the dataset-specific models in 5.8. It is refitted here on the **train + validation** days of **all four** strong datasets (5,000 rows each). This final fit is saved in 6.5 and used by the website. Its expected accuracy in a new building is the leave-one-building-out result above, not a score of this fit (every strong building is now in its training data).

# In[154]:


universal_pool = pooled_rows(STRONG_DATASETS, ["train", "validation"])
universal_final = make_model(universal_model_name, universal_params)
universal_final.fit(universal_pool[UNIVERSAL_FEATURES], universal_pool[TARGET])
print("Training rows per dataset:", universal_pool.groupby("dataset").size().loc[STRONG_DATASETS].to_dict())

universal_classifier = universal_final.named_steps["model"]
if universal_model_name == "Logistic Regression":
    # Coefficients on the standardised features: sign = direction, size = strength (as in 5.8.1)
    universal_explanation = pd.DataFrame({"feature": UNIVERSAL_FEATURES, "coefficient": universal_classifier.coef_[0]})
    universal_explanation["odds ratio per 1 std"] = np.exp(universal_explanation["coefficient"])
    universal_explanation = universal_explanation.sort_values("coefficient", key=abs, ascending=False)
elif universal_model_name == "Decision Tree":
    print(export_text(universal_classifier, feature_names=UNIVERSAL_FEATURES, max_depth=3))
    universal_explanation = pd.DataFrame({"feature": UNIVERSAL_FEATURES, "importance": universal_classifier.feature_importances_})
else:
    universal_explanation = pd.DataFrame({"feature": UNIVERSAL_FEATURES})

# Permutation importance on the pooled TEST days (model-agnostic, as in 5.8.3)
universal_test = pooled_rows(STRONG_DATASETS, ["test"])
importance = permutation_importance(universal_final, universal_test[UNIVERSAL_FEATURES], universal_test[TARGET],
                                    scoring="f1", n_repeats=5, random_state=SEED)
universal_explanation = universal_explanation.merge(pd.DataFrame({"feature": UNIVERSAL_FEATURES,
                                                                  "F1 drop when shuffled": importance.importances_mean}), on="feature")
universal_explanation.to_csv(TABLES / "59_universal_interpretation.csv", index=False)
universal_explanation.round(3)


# **How the universal model decides**
# - **Light is by far the most important input:** its coefficient is the largest (+2.51 per standard deviation, odds ratio about 12), and shuffling it lowers the pooled test F1 by 0.50. Rooms are lit when people are there, in every one of the four buildings.
# - **Humidity (+0.68) and CO₂ (+0.58)** also raise the probability of "occupied": people breathe out water vapour and CO₂. Their permutation importance is small (0.025 and 0.002), because once light is known they add little; they mainly help in dim conditions.
# - **Temperature** has a small positive coefficient (+0.16) and no measurable importance. Its level depends more on the building's heating and climate (Singapore vs Europe) than on the people.
# - All signs agree with the physics and with Part I (3.5.4), which makes the model easy to explain: more light, more humidity and more CO₂ mean "more likely occupied".
# - **Strong regularisation** (C = 0.01) was chosen: a simple, smooth model transfers best to buildings that were not in the training data.

# ## 6. Final Model: Saving and Demonstration
# 
# ### 6.1 Saving the final models
# 
# The final model of each dataset (selected in 5.7) is a complete scikit-learn pipeline (scaler, if any, plus classifier), already fitted on train + validation. All seven are saved in **one file**, `models/best_occupancy_model.joblib`, together with the information needed to use them correctly: feature names and order, threshold, training and test periods, test metrics and library versions. The same information (without the fitted objects) is written to a readable JSON file.
# 
# The models are **dataset-specific**: each one has only been validated on later days of the rooms it was trained on.

# In[155]:


def period(rows):
    # first and last day of some rows, as text
    return f"{rows['time'].min():%Y-%m-%d} to {rows['time'].max():%Y-%m-%d}"

final_bundle = {"title": "Smart Building Occupancy Detector",
                "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
                "light_transform": "light_log = log(1 + light in lux)",
                "models": {}}
for dataset_name in DATASETS:
    model_name = final_choice[dataset_name]
    rows = model_data[model_data["dataset"] == dataset_name]
    row = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]
    final_bundle["models"][dataset_name] = {
        "pipeline": fitted_models[(dataset_name, "ENV", model_name)],
        "algorithm": model_name,
        "hyperparameters": row["best params"],
        "features": features_for("ENV", dataset_name),             # the order matters
        "threshold": 0.5,
        "role": ROLE[dataset_name],
        "rooms": sorted(rows["room"].unique()),
        "periods per room": {room: "train + validation " + period(rows[(rows["room"] == room) & (rows["split"] != "test")])
                                   + " | test " + period(rows[(rows["room"] == room) & (rows["split"] == "test")])
                             for room in sorted(rows["room"].unique())},
        "test metrics": {metric: round(float(row[metric]), 4) for metric in
                         ["F1", "balanced accuracy", "recall", "precision", "accuracy", "ROC-AUC"]},
        "test rows": int(row["n"]),
    }

model_file = MODELS / "best_occupancy_model.joblib"
joblib.dump(final_bundle, model_file)

metadata = {"title": final_bundle["title"], "created": final_bundle["created"], "versions": final_bundle["versions"],
            "light_transform": final_bundle["light_transform"], "models": {}}
for dataset_name, entry in final_bundle["models"].items():
    metadata["models"][dataset_name] = {key: value for key, value in entry.items() if key != "pipeline"}
with open(MODELS / "best_occupancy_model_metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)
print("Saved", model_file.name, f"({model_file.stat().st_size / 1e6:.1f} MB) and the metadata JSON")
pd.DataFrame(metadata["models"]).T[["algorithm", "features", "role", "rooms", "test rows"]]


# ### 6.2 Loading the saved model and predicting
# 
# This is all that another program needs: load the file, build a table with the features in the saved order, call the pipeline. No retraining.

# In[156]:


loaded = joblib.load(MODELS / "best_occupancy_model.joblib")

def predict_occupancy(bundle, dataset_name, temperature, humidity, light_lux, co2):
    # Predict one 5-minute slot with the saved model of one dataset. Returns (class, probability of occupied).
    entry = bundle["models"][dataset_name]
    values = {"temperature": temperature, "humidity": humidity, "light_log": np.log1p(light_lux), "co2": co2}
    one_row = pd.DataFrame([[values[feature] for feature in entry["features"]]], columns=entry["features"])
    probability = entry["pipeline"].predict_proba(one_row)[0, 1]
    predicted_class = int(entry["pipeline"].predict(one_row)[0])      # scikit-learn's rule: occupied if probability > 0.5
    return predicted_class, probability

# Example: one real held-out test slot per dataset (an occupied one), predicted by the loaded model
examples = []
for dataset_name in DATASETS:
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")]
    slot = test_rows[test_rows[TARGET] == 1].sample(n=1, random_state=SEED).iloc[0]
    light_lux = np.expm1(slot["light_log"]) if not pd.isna(slot["light_log"]) else 0.0
    predicted_class, probability = predict_occupancy(loaded, dataset_name, slot["temperature"], slot["humidity"], light_lux, slot["co2"])
    examples.append({"dataset": dataset_name, "room": slot["room"], "time": slot["time"],
                     "temperature": round(slot["temperature"], 2), "humidity": round(slot["humidity"], 2) if not pd.isna(slot["humidity"]) else None,
                     "light (lux)": round(light_lux, 1), "co2": round(slot["co2"], 1),
                     "true label": int(slot[TARGET]), "predicted": predicted_class, "P(occupied)": round(probability, 3)})
pd.DataFrame(examples)


# ### 6.3 Check: the demo function gives the same predictions as the saved model
# 
# For every dataset, 300 held-out test slots are predicted twice: (1) directly with the saved pipeline on the Part II feature table, and (2) through `predict_occupancy`, which starts from the raw readings in lux, as a user would type them. Both must agree.

# In[157]:


check_rows = []
for dataset_name in DATASETS:
    entry = loaded["models"][dataset_name]
    test_rows = model_data[(model_data["dataset"] == dataset_name) & (model_data["split"] == "test")].sample(n=300, random_state=SEED)
    direct_prob = entry["pipeline"].predict_proba(test_rows[entry["features"]])[:, 1]
    direct_class = entry["pipeline"].predict(test_rows[entry["features"]]).astype(int)
    demo_class = []
    demo_prob = []
    for index, slot in test_rows.iterrows():
        light_lux = np.expm1(slot["light_log"]) if not pd.isna(slot["light_log"]) else 0.0
        predicted_class, probability = predict_occupancy(loaded, dataset_name, slot["temperature"], slot["humidity"], light_lux, slot["co2"])
        demo_class.append(predicted_class)
        demo_prob.append(probability)
    check_rows.append({"dataset": dataset_name, "slots checked": len(test_rows),
                       "same class": int((np.array(demo_class) == direct_class).sum()),
                       "largest probability difference": float(np.max(np.abs(np.array(demo_prob) - direct_prob))),
                       "same as the model saved in 5.7": bool(np.allclose(
                           fitted_models[(dataset_name, "ENV", final_choice[dataset_name])].predict_proba(test_rows[entry["features"]])[:, 1],
                           direct_prob))})
pd.DataFrame(check_rows)


# ### 6.4 Interactive demo: Smart Building Occupancy Detector
# 
# Choose the dataset whose model should be used, type the four readings and press **Predict**. The form calls `predict_occupancy` on the saved model loaded in 6.2, so it shows real model output, nothing is hard-coded. (In a notebook viewer that does not run Python, for example a static HTML export, the form is not interactive; the example and check above show the same function at work.)
# 
# **Limitations shown with every prediction:** the model was validated only on later days of the rooms of that dataset; it is a prototype, not connected to real sensors, and it has not been validated for any other building.

# In[158]:


try:
    import ipywidgets as widgets
    from IPython.display import display
except ImportError:
    widgets = None
    print("ipywidgets is not installed (pip install ipywidgets); use predict_occupancy(...) directly instead.")

def describe_prediction(dataset_name, temperature, humidity, light_lux, co2):
    # Text shown by the demo: class, probability, model, validated performance and limitation
    entry = loaded["models"][dataset_name]
    predicted_class, probability = predict_occupancy(loaded, dataset_name, temperature, humidity, light_lux, co2)
    lines = [f"Prediction: {'OCCUPIED' if predicted_class == 1 else 'UNOCCUPIED'}",
             f"Probability of occupied: {probability:.1%} (threshold {entry['threshold']})",
             f"Model: {entry['algorithm']} trained on {dataset_name} ({', '.join(entry['rooms'])})",
             f"Inputs used: {', '.join(entry['features'])}",
             f"Validated performance on later {dataset_name} days: F1 {entry['test metrics']['F1']:.2f}, "
             f"balanced accuracy {entry['test metrics']['balanced accuracy']:.2f}",
             f"Limitation: validated only on {dataset_name} rooms ({entry['role']} dataset); not validated for other buildings. Prototype, not connected to sensors."]
    if "light_log" not in entry["features"]:
        lines.append("Note: this dataset has no light sensor, so the light value is ignored.")
    if "humidity" not in entry["features"]:
        lines.append("Note: this dataset has no humidity sensor, so the humidity value is ignored.")
    return "\n".join(lines)

if widgets is not None:
    dataset_box = widgets.Dropdown(options=DATASETS, value="Graz", description="Model of:")
    temperature_box = widgets.FloatText(value=22.5, description="Temp. (°C)")
    humidity_box = widgets.FloatText(value=35.0, description="RH (%)")
    light_box = widgets.FloatText(value=400.0, description="Light (lux)")
    co2_box = widgets.FloatText(value=650.0, description="CO₂ (ppm)")
    predict_button = widgets.Button(description="Predict", button_style="primary")
    output = widgets.Output()

    def on_predict(button):
        output.clear_output()
        with output:
            print(describe_prediction(dataset_box.value, temperature_box.value, humidity_box.value,
                                      light_box.value, co2_box.value))

    predict_button.on_click(on_predict)
    display(widgets.HTML("<h3>Smart Building Occupancy Detector</h3>"),
            widgets.VBox([dataset_box, temperature_box, humidity_box, light_box, co2_box, predict_button, output]))


# In[159]:


# The same function without the form: two typed-in situations for the Graz model
print(describe_prediction("Graz", temperature=22.5, humidity=35.0, light_lux=400.0, co2=650.0))
print()
print(describe_prediction("Graz", temperature=20.0, humidity=35.0, light_lux=2.0, co2=420.0))


# ### 6.5 The universal model: one model for any room
# 
# The model chosen in 5.9 is saved in its own file, `models/universal_occupancy_model.joblib`, with the information needed to use it: the feature order, the threshold, the datasets it was trained on and its leave-one-building-out results. A readable copy (without the fitted object) is written to `models/universal_occupancy_model_metadata.json`.
# 
# Using it needs **no dataset choice**: type the four readings and get "occupied" or "empty". The website in `webapp/` loads exactly this file.

# In[160]:


universal_bundle = {
    "title": "Smart Building Occupancy Detector: universal model",
    "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
    "pipeline": universal_final,
    "algorithm": universal_model_name,
    "hyperparameters": str(universal_params),
    "features": UNIVERSAL_FEATURES,                                      # the order matters
    "light_transform": "light_log = log(1 + light in lux)",
    "threshold": 0.5,
    "trained on": STRONG_DATASETS,
    "left out (weak)": WEAK_DATASETS,
    "rows per dataset": ROWS_PER_DATASET,
    "leave-one-building-out test F1": {row["building"]: round(float(row["universal model (building NOT seen)"]), 4)
                                       for index, row in universal_comparison.iterrows()},
    "mean leave-one-building-out test F1": round(float(universal_comparison["universal model (building NOT seen)"].mean()), 4),
    "mean leave-one-building-out balanced accuracy": round(float(universal_comparison["universal balanced accuracy"].mean()), 4),
}
# Extra information for the website (webapp/): the evidence behind the model, as plain numbers and text
universal_bundle["own model test F1"] = {row["building"]: round(float(row["own model (building seen)"]), 4)
                                         for index, row in universal_comparison.iterrows()}
universal_bundle["hour baseline test F1"] = {row["building"]: round(float(row["hour baseline"]), 4)
                                             for index, row in universal_comparison.iterrows()}
universal_bundle["dataset strength"] = [{"dataset": row["dataset"], "test F1": round(float(row["test F1"]), 3),
                                         "balanced accuracy": round(float(row["test bal. acc."]), 3),
                                         "hour baseline F1": round(float(row["hour baseline test F1"]), 3),
                                         "sensors": row["sensors measured"], "strong": bool(row["strong"])}
                                        for index, row in strength.iterrows()]
universal_bundle["algorithm comparison"] = [{"model": row["model"], "mean validation F1": round(float(row["mean validation F1"]), 3),
                                             "mean test F1 (unseen building)": round(float(row["mean_test_F1"]), 3)}
                                            for index, row in universal_summary[universal_summary["version"] == "raw readings"].iterrows()]

# Real moments for the website: random held-out TEST slots (never used for training), 2 occupied + 1 empty per strong dataset
demo_examples = []
for dataset_name in STRONG_DATASETS:
    test_rows = universal_data[(universal_data["dataset"] == dataset_name) & (universal_data["split"] == "test")]
    chosen_rows = pd.concat([test_rows[test_rows[TARGET] == 1].sample(n=2, random_state=SEED),
                             test_rows[test_rows[TARGET] == 0].sample(n=1, random_state=SEED)])
    for index, slot in chosen_rows.iterrows():
        time_text = f"{slot['time']:%A %H:%M}" if dataset_name == "Munich" else f"{slot['time']:%d %b %Y, %H:%M}"   # Munich has no real dates
        demo_examples.append({"dataset": dataset_name, "room": slot["room"], "time": time_text,
                              "temperature": round(float(slot["temperature"]), 1), "humidity": round(float(slot["humidity"]), 1),
                              "light": round(float(np.expm1(slot["light_log"])), 0), "co2": round(float(slot["co2"]), 0),
                              "true label": int(slot[TARGET])})
universal_bundle["examples"] = demo_examples
print(len(demo_examples), "example slots saved for the website")

universal_file = MODELS / "universal_occupancy_model.joblib"
joblib.dump(universal_bundle, universal_file)
with open(MODELS / "universal_occupancy_model_metadata.json", "w", encoding="utf-8") as file:
    json.dump({key: value for key, value in universal_bundle.items() if key != "pipeline"}, file, indent=2)
print("Saved", universal_file.name, f"({universal_file.stat().st_size / 1e3:.0f} kB) and the metadata JSON")


# In[161]:


universal_loaded = joblib.load(MODELS / "universal_occupancy_model.joblib")

def predict_any_room(model_bundle, temperature, humidity, light_lux, co2):
    # One prediction with the universal model: no dataset to choose. Returns (class, probability of occupied).
    values = {"temperature": temperature, "humidity": humidity, "light_log": np.log1p(light_lux), "co2": co2}
    one_row = pd.DataFrame([[values[feature] for feature in model_bundle["features"]]], columns=model_bundle["features"])
    probability = model_bundle["pipeline"].predict_proba(one_row)[0, 1]
    predicted_class = int(model_bundle["pipeline"].predict(one_row)[0])
    return predicted_class, probability

# Check: the function, starting from lux, gives the same answers as the fitted model on 300 test slots per strong dataset
universal_check = []
for dataset_name in STRONG_DATASETS:
    test_rows = universal_data[(universal_data["dataset"] == dataset_name) & (universal_data["split"] == "test")].sample(n=300, random_state=SEED)
    direct = universal_final.predict(test_rows[UNIVERSAL_FEATURES]).astype(int)
    through_function = []
    for index, slot in test_rows.iterrows():
        predicted_class, probability = predict_any_room(universal_loaded, slot["temperature"], slot["humidity"],
                                                        np.expm1(slot["light_log"]), slot["co2"])
        through_function.append(predicted_class)
    universal_check.append({"dataset": dataset_name, "slots checked": len(test_rows),
                            "same class": int((np.array(through_function) == direct).sum())})
universal_check = pd.DataFrame(universal_check)
universal_check


# In[162]:


def describe_any_room(temperature, humidity, light_lux, co2):
    # Text shown by the universal demo
    predicted_class, probability = predict_any_room(universal_loaded, temperature, humidity, light_lux, co2)
    return "\n".join([f"Prediction: {'OCCUPIED' if predicted_class == 1 else 'EMPTY'}",
                      f"Probability of occupied: {probability:.1%} (threshold {universal_loaded['threshold']})",
                      f"Model: one universal {universal_loaded['algorithm']} trained on {', '.join(universal_loaded['trained on'])}",
                      f"Expected F1 in a building it has never seen: {universal_loaded['mean leave-one-building-out test F1']:.2f} "
                      "(mean of the leave-one-building-out tests, 5.9)",
                      "Limitation: prototype, not connected to sensors; tested on offices and university rooms in four countries."])

print(describe_any_room(temperature=22.5, humidity=35.0, light_lux=400.0, co2=650.0))
print()
print(describe_any_room(temperature=20.0, humidity=35.0, light_lux=2.0, co2=420.0))

if widgets is not None:
    u_temperature = widgets.FloatText(value=22.5, description="Temp. (°C)")
    u_humidity = widgets.FloatText(value=35.0, description="RH (%)")
    u_light = widgets.FloatText(value=400.0, description="Light (lux)")
    u_co2 = widgets.FloatText(value=650.0, description="CO₂ (ppm)")
    u_button = widgets.Button(description="Predict", button_style="primary")
    u_output = widgets.Output()

    def on_universal_predict(button):
        u_output.clear_output()
        with u_output:
            print(describe_any_room(u_temperature.value, u_humidity.value, u_light.value, u_co2.value))

    u_button.on_click(on_universal_predict)
    display(widgets.HTML("<h3>Occupancy Detector for any room (universal model)</h3>"),
            widgets.VBox([u_temperature, u_humidity, u_light, u_co2, u_button, u_output]))


# ## 7. Quality-Control Checks
# 
# The checks below re-test, in code, the methodological rules of this notebook.

# In[163]:


qc = []
qc.append([f"{len(DATASETS)} datasets and {data['room'].nunique()} rooms in train, validation and test",
           all(model_data[model_data["split"] == part]["room"].nunique() == data["room"].nunique() for part in ["train", "validation", "test"])
           and model_data["dataset"].nunique() == len(DATASETS)])
qc.append(["split is chronological in every room (train < validation < test)",
           bool((latest_train < earliest_validation).all() and (latest_validation < earliest_test).all())])
qc.append(["no label was filled or invented (same labelled rows as Part I, minus incomplete rows)",
           len(model_data) + int(missing_table["rows left out"].sum()) == len(data)])
qc.append(["target, identifiers and excluded proxies are never inputs",
           TARGET not in all_inputs and len(all_inputs & set(EXCLUDED)) == 0])
qc.append(["co2_change_15min uses only past values", bool(difference.max() < 1e-9)])
qc.append(["every model has its scaler inside the pipeline (fitted on training rows only)",
           all(("scaler" in model.named_steps) == NEEDS_SCALING[key[2]] for key, model in fitted_models.items() if model is not None)])
qc.append(["all feature-set comparisons of a dataset use the same test rows",
           all(results_table[results_table["dataset"] == name]["n"].nunique() == 1 for name in DATASETS)])
qc.append(["ROBOD rebuild with +8 h is identical to Part I", bool(identical)])
qc.append(["saved model file loads and reproduces the fitted models", bool(pd.DataFrame(check_rows)["same as the model saved in 5.7"].all())])
qc.append([f"demo function gives the same class as the saved pipeline ({pd.DataFrame(check_rows)['slots checked'].sum():,} test slots)",
           bool((pd.DataFrame(check_rows)["same class"] == pd.DataFrame(check_rows)["slots checked"]).all())])
qc.append(["universal model: only strong datasets in its training data (5.9.1 rule)",
           set(universal_pool["dataset"].unique()) == set(STRONG_DATASETS) and len(set(STRONG_DATASETS) & set(WEAK_DATASETS)) == 0])
qc.append(["universal model: held-out building never in its own training data (leave-one-building-out)",
           all(row["held-out building"] not in row["trained on"] for index, row in universal_results.iterrows())])
qc.append(["universal model: saved file and demo function give the same class as the fitted model",
           bool((universal_check["same class"] == universal_check["slots checked"]).all())])
qc_table = pd.DataFrame(qc, columns=["check", "passed"])
qc_table.to_csv(TABLES / "7_quality_checks.csv", index=False)
print("Checks passed:", int(qc_table["passed"].sum()), "of", len(qc_table))
qc_table


# ## 8. Conclusions and Limitations
# 
# The data findings of Part I are summarised in 3.6; this section answers the research questions of Part II.
# 
# ### Answers to the research questions (test results)
# 
# | | Answer |
# |---|---|
# | **RQ1** single sensors | Light alone detects occupancy well where it is measured (test F1 0.993 UCI, 0.924 Munich, 0.904 ROBOD, 0.854 Graz), but only moderately in OU44 (0.718) and Aalborg (0.614). CO₂ alone is moderate (0.49-0.76) except in Aalto (0.849); in Munich the CO₂ change works far better than the CO₂ level (0.852 vs 0.500). Temperature and humidity alone are weak, except temperature in OU44 (0.721). |
# | **RQ2** sensor fusion | Fusion helps where no single sensor suffices: Aalborg +0.181 F1, Aalto +0.119, Graz +0.021, OU44 +0.019. It adds nothing in UCI and slightly less in ROBOD (-0.008) and Munich (-0.030), where light already separates the classes. Fusion is useful, not universally superior. |
# | **RQ3** rooms and datasets | Differences between datasets (best F1 0.737-0.995) are larger than between algorithms. Rooms of one building also differ (ROBOD 0.745-0.939, Aalborg 0.576-0.827, Munich 0.855-0.953). Rooms not seen in training can lose much performance (ROBOD-Room4: 0.939 -> 0.641, Munich-OfficeA: 0.953 -> 0.570). |
# | **RQ4** beyond time of day | Mostly yes. During weekday working hours the schedule baseline drops to chance or near it (balanced accuracy 0.500 in ROBOD, Aalborg, Graz and OU44, 0.551 in Munich), while the sensor models keep 0.770-0.896. OU44 is the exception: its sensors reach only 0.568 there and do not beat the schedule on all test slots. Adding time features to the sensors did not clearly improve the test results. |
# | **RQ5** one model for any room | Yes, for rooms like those in the strong datasets. One Logistic Regression trained on UCI, ROBOD, Graz and Munich (temperature, humidity, light, CO₂) reaches a mean test F1 of 0.861 on buildings it has never seen (UCI 0.980, ROBOD 0.905, Graz 0.847, Munich 0.713), against 0.922 for the dedicated models. Aalborg, Aalto and OU44 were left out as weak (5.9.1). Light is the key input; per-room normalisation did not help. |
# 
# **Best model.** For a user who wants **one model for any room**: the universal model of 5.9 (saved in 6.5 and used by the website). For the best accuracy inside one known building: a Decision Tree on temperature, humidity, light and CO₂, trained separately per dataset: interpretable, stable over time and cheap. Its test F1 is 0.993 (UCI), 0.896 (ROBOD) and 0.875 (Graz) in the primary datasets, and 0.925 (Munich), 0.772 (Aalborg) and 0.737 (OU44) in the secondary ones.
# 
# ### Limitations
# - **Labels differ between datasets** (photos, cameras with object detection, manual image labels, door cameras, occupants' own entries, logbooks), so differences in performance are not only differences in sensor quality.
# - **Light is partly a behavioural signal:** occupants switch lights on. It is an environmental measurement and allowed as input, but a room with daylight and no switching would be harder.
# - **Short test periods:** UCI has 3 test days, Munich-OfficeB 3 days and ROBOD 4-7 days in December; ROBOD-Room1 cannot be evaluated.
# - **ROBOD clock:** the +8 h shift is an assumption; with 0 h the ROBOD results are much worse (Experiment E).
# - **Aalborg** is secondary evidence (43% missing labels, unstable labels); **Aalto** is a small laboratory with a renovation between training and test.
# - **OU44** labels include people counted at night in dark rooms; these probable counting errors were kept as published and lower the OU44 scores.
# - **Munich** has no real dates (placeholder dates, all days treated as working days) and only two offices.
# - **Universal model (5.9):** trained on only four strong datasets (offices, lecture rooms and labs in Belgium, Singapore, Austria and Germany). Its leave-one-building-out results estimate how it does in a similar new building; homes, schools or rooms with daylight and no lights switched on were not tested. The strong datasets were selected with their own test results (5.9.1).
# - **No energy savings or HVAC control** were implemented or measured; the demo is a prototype that is not connected to sensors.
# - The MLP's early stopping uses a random 10% of its training rows internally (time order is not respected inside that step).

# ---
# ## Appendices to Part II (optional supplementary material)
# These experiments support decisions made in Part II but are not needed to follow the main pipeline.

# ### Appendix D: Do the forward-filled sensor values change the results?
# 
# Part I filled sensor gaps of up to 15 minutes with the last reading and flagged them (`sensor_filled`). Here each final model is retrained **without** any filled row and both versions are tested on the test rows that contain only real readings.

# In[164]:


fill_rows = []
for dataset_name in DATASETS:
    model_name = final_choice[dataset_name]
    rows = model_data[model_data["dataset"] == dataset_name]
    features = features_for("ENV", dataset_name)
    params = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]["params"]
    train_validation = rows[rows["split"] != "test"]
    observed_test = rows[(rows["split"] == "test") & (rows["sensor_filled"] == 0)]
    original = fitted_models[(dataset_name, "ENV", model_name)]
    without_filled = make_model(model_name, params)
    without_filled.fit(train_validation.loc[train_validation["sensor_filled"] == 0, features],
                       train_validation.loc[train_validation["sensor_filled"] == 0, TARGET])
    fill_rows.append({"dataset": dataset_name, "model": model_name,
                      "filled rows in train + validation": int(train_validation["sensor_filled"].sum()),
                      "test F1, original model": f1_score(observed_test[TARGET], original.predict(observed_test[features])),
                      "test F1, trained without filled rows": f1_score(observed_test[TARGET], without_filled.predict(observed_test[features]))})
fill_table = pd.DataFrame(fill_rows)
fill_table["difference"] = fill_table["test F1, trained without filled rows"] - fill_table["test F1, original model"]
fill_table.to_csv(TABLES / "D_forward_fill_sensitivity.csv", index=False)
fill_table.round(4)


# ### Appendix E: Choosing the decision threshold on the validation data
# 
# All results above use the threshold 0.5. Here, for each final model, the threshold that maximises F1 on the **validation** days (model fitted on the training days, thresholds 0.10 to 0.90 in steps of 0.05) is chosen and then applied once to the test days. This shows whether a tuned threshold would help, without touching the test data during the choice.

# In[165]:


threshold_rows = []
for dataset_name in DATASETS:
    model_name = final_choice[dataset_name]
    rows = model_data[model_data["dataset"] == dataset_name]
    train, validation, test, train_validation = get_parts(rows)
    features = features_for("ENV", dataset_name)
    params = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]["params"]
    model = make_model(model_name, params)
    model.fit(train[features], train[TARGET])
    validation_prob = model.predict_proba(validation[features])[:, 1]
    best_threshold = 0.5
    best_f1 = f1_score(validation[TARGET], (validation_prob >= 0.5).astype(int))
    for threshold in np.arange(0.10, 0.91, 0.05):
        f1 = f1_score(validation[TARGET], (validation_prob >= threshold).astype(int), zero_division=0)
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            best_threshold = threshold
    test_prob = test_probabilities[(dataset_name, "ENV", model_name)]
    at_half = evaluate(test[TARGET], fitted_models[(dataset_name, "ENV", model_name)].predict(test[features]), test_prob)
    at_best = evaluate(test[TARGET], (test_prob >= best_threshold).astype(int), test_prob)
    threshold_rows.append({"dataset": dataset_name, "model": model_name, "threshold chosen on validation": round(best_threshold, 2),
                           "test F1 at 0.5": at_half["F1"], "test F1 at chosen threshold": at_best["F1"],
                           "test recall at 0.5": at_half["recall"], "test recall at chosen threshold": at_best["recall"]})
threshold_table = pd.DataFrame(threshold_rows)
threshold_table.to_csv(TABLES / "E_threshold_check.csv", index=False)
threshold_table.round(3)


# ### Appendix F: Cross-room transfer inside ROBOD, Aalborg, OU44 and Munich
# 
# The main experiments train on the training days of **all** rooms of a dataset. Here, for each room, the model is trained on the train + validation days of the **other** rooms only and tested on the held-out room's test days ("leave one room out"). This shows how well a model would work in a new room of the same building. Algorithm and hyperparameters are those of the final model. This is an extra experiment and is not mixed with the main results.

# In[166]:


transfer_rows = []
for dataset_name in ["ROBOD", "Aalborg", "OU44", "Munich"]:
    model_name = final_choice[dataset_name]
    rows = model_data[model_data["dataset"] == dataset_name]
    features = features_for("ENV", dataset_name)
    params = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == model_name)].iloc[0]["params"]
    for room in sorted(rows["room"].unique()):
        other_rooms = rows[(rows["room"] != room) & (rows["split"] != "test")]
        room_test = rows[(rows["room"] == room) & (rows["split"] == "test")]
        model = make_model(model_name, params)
        model.fit(other_rooms[features], other_rooms[TARGET])
        prediction = model.predict(room_test[features])
        metrics = evaluate(room_test[TARGET], prediction, model.predict_proba(room_test[features])[:, 1])
        within = room_results[room_results["room"] == room].iloc[0]
        transfer_rows.append({"dataset": dataset_name, "room": room, "model": short_name[model_name],
                              "F1, room seen in training": within["F1"], "F1, room NOT seen": metrics["F1"],
                              "bal. acc., room seen": within["balanced accuracy"], "bal. acc., room NOT seen": metrics["balanced accuracy"],
                              "reliable": within["reliable"]})
transfer_table = pd.DataFrame(transfer_rows)
transfer_table.to_csv(TABLES / "F_cross_room_transfer.csv", index=False)
transfer_table.round(3)


# **What the transfer test shows.** For most rooms, a model trained only on the **other** rooms of the same building does about as well as the model that also saw the room (Aalborg A, B, D, E within 0.004 F1; ROBOD Rooms 2 and 3 and OU44-Room1 slightly better). Several rooms lose clearly: **ROBOD-Room4 (0.939 -> 0.641)**, an office that is occupied most of the time and differs from the lecture rooms, ROBOD-Room5 (library, 0.929 -> 0.859), Aalborg-F (0.701 -> 0.660), OU44-Room2 (0.746 -> 0.690) and OU44-Room3 (0.752 -> 0.670). In Munich, where only one other office is available for training, the loss is largest: **Munich-OfficeA 0.953 -> 0.570** and Munich-OfficeB 0.855 -> 0.772. Aalborg-C even gains (0.655 -> 0.699). So a model can often move to a similar room of the same building, but not safely to a different type of room, and even less to another building.

# ### Appendix G: Unsupervised view with PCA and K-Means
# 
# Part I left PCA and K-Means for Part II. They do not use the labels, so they answer a different question: **do the sensor readings form natural groups that match occupancy?**
# - **PCA** finds new axes (principal components) that keep as much of the variance of the standardised features as possible. Two components allow a 2-D picture of the four sensors.
# - **K-Means** (Lab 17) with k = 2 splits the training slots into two clusters by distance to two centres. Each cluster is then named after the label that is most common in it (using training labels only), and the agreement with the true labels is measured on the test days.
# 
# Scaler, PCA and K-Means are fitted on the training days only.

# In[167]:


pca_rows = []
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
for ax, dataset_name in zip(axes, ["UCI", "ROBOD", "Graz"]):
    rows = model_data[model_data["dataset"] == dataset_name]
    train, validation, test, train_validation = get_parts(rows)
    features = features_for("ENV", dataset_name)
    scaler = StandardScaler().fit(train[features])
    pca = PCA(n_components=2, random_state=SEED).fit(scaler.transform(train[features]))
    kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=SEED).fit(scaler.transform(train[features]))

    train_cluster = kmeans.predict(scaler.transform(train[features]))
    cluster_to_label = {}
    for cluster in [0, 1]:
        cluster_to_label[cluster] = int(train.loc[train_cluster == cluster, TARGET].mean() >= 0.5)
    test_cluster = kmeans.predict(scaler.transform(test[features]))
    test_label_from_cluster = np.array([cluster_to_label[cluster] for cluster in test_cluster])
    pca_rows.append({"dataset": dataset_name, "variance explained by PC1 + PC2 (%)": round(pca.explained_variance_ratio_.sum() * 100, 1),
                     "cluster -> label": str(cluster_to_label),
                     "K-Means test accuracy": accuracy_score(test[TARGET], test_label_from_cluster),
                     "K-Means test F1": f1_score(test[TARGET], test_label_from_cluster, zero_division=0)})

    sample = test.sample(n=min(2000, len(test)), random_state=SEED)
    points = pca.transform(scaler.transform(sample[features]))
    for label_value, colour, name in [(0, EMPTY_COLOR, "empty"), (1, OCCUPIED_COLOR, "occupied")]:
        chosen_points = points[sample[TARGET].to_numpy() == label_value]
        ax.scatter(chosen_points[:, 0], chosen_points[:, 1], s=5, alpha=0.4, color=colour, label=name)
    ax.set_title(f"{dataset_name}: test slots on the first two principal components")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}% of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
save_figure("G_pca_kmeans")
plt.show()
pca_table = pd.DataFrame(pca_rows)
pca_table.to_csv(TABLES / "G_pca_kmeans.csv", index=False)
pca_table.round(3)


# In[168]:


# Elbow method (Lab 17): within-cluster sum of squares (inertia) for k = 1..8, Graz training days
graz_train = model_data[(model_data["dataset"] == "Graz") & (model_data["split"] == "train")]
graz_scaled = StandardScaler().fit_transform(graz_train[features_for("ENV", "Graz")])
inertia = []
for k in range(1, 9):
    inertia.append(KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED).fit(graz_scaled).inertia_)
plt.figure(figsize=(6, 3.5))
plt.plot(range(1, 9), inertia, marker="o")
plt.xlabel("Number of clusters k")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow curve, Graz training days (ENV features)")
plt.grid(alpha=0.3)
save_figure("G_elbow_graz")
plt.show()


# **What PCA and K-Means show**
# - Two principal components keep 61.5% (ROBOD) to 85.4% (UCI) of the variance of the four standardised sensors.
# - In the PCA plots, occupied and empty slots partly separate along the first component (mainly light and CO₂), but overlap.
# - K-Means with 2 clusters, which never sees the labels, matches occupancy fairly well only in **Graz (test accuracy 0.919, F1 0.818)**. In UCI (0.746) and ROBOD (0.654) the two natural clusters are driven by other things (for example day vs night or weather), not by occupancy.
# - Conclusion: the sensor data do not split into "occupied" and "empty" by themselves. Supervised learning with labels is needed, which justifies the approach of this project.

# ### Appendix H: What a random split would have shown
# 
# The labs use `train_test_split`, which picks test rows at random. Section 5.2.3 explains why this is wrong for 5-minute time series. Here the effect is measured: the final Decision Tree setting of each primary dataset is trained and tested once with a random 70/30 split (stratified, as in Lab 15) and once with the chronological split of this notebook.

# In[169]:


from sklearn.model_selection import train_test_split

random_rows = []
for dataset_name in ["UCI", "ROBOD", "Graz"]:
    rows = model_data[model_data["dataset"] == dataset_name]
    features = features_for("ENV", dataset_name)
    params = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == "Decision Tree")].iloc[0]["params"]
    X_train, X_test, y_train, y_test = train_test_split(rows[features], rows[TARGET], test_size=0.30,
                                                        stratify=rows[TARGET], random_state=SEED)
    random_model = make_model("Decision Tree", params).fit(X_train, y_train)
    chronological = env_models[(env_models["dataset"] == dataset_name) & (env_models["model"] == "Decision Tree")].iloc[0]
    random_rows.append({"dataset": dataset_name, "test F1, random split": f1_score(y_test, random_model.predict(X_test)),
                        "test F1, chronological split": chronological["F1"]})
random_table = pd.DataFrame(random_rows)
random_table["optimism (random - chronological)"] = random_table["test F1, random split"] - random_table["test F1, chronological split"]
random_table.to_csv(TABLES / "H_random_vs_chronological.csv", index=False)
random_table.round(3)


# **Result.** The difference is small and goes both ways: the random split gives a lower F1 in UCI (0.966 vs 0.993) and Graz (0.868 vs 0.875) and a higher one in ROBOD (0.913 vs 0.896). Two reasons:
# - Here the leakage effect is weak, because light alone separates occupied and empty slots so clearly that near-copies in the training data add little. It would matter more for models that memorise single rows (for example KNN with k = 1).
# - The two test sets are not the same rows. The random test set mixes all days, including weekends and nights that are easy, while the chronological test set is the last days only.
# 
# The conclusion is not that a random split would be fine. Only the chronological split answers the question a building needs answered: how well does a model trained on the past work on **future** days? A random split cannot measure that, whatever its score.
