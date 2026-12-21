# Is Anyone in the Room? Privacy-Preserving Occupancy Detection from Environmental Sensors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/David-Gevorgian/smart-building-occupancy-ml/blob/main/smart_building_occupancy.ipynb)

An end-to-end machine learning project that detects whether a room is **occupied (1)** or **empty (0)** from four
environmental sensors only (temperature, relative humidity, light and CO₂), without cameras. It covers data collection
from seven public datasets, cleaning, exploratory data analysis, classification with five course algorithms,
interpretation, PCA and K-Means, and **one universal model** that works in buildings it has never seen. A small website
shows the final model at work.

**Author:** David Gevorgian , Aram Davtyan
**Supervisor:** Varazdat Avetisyan , Varuzhan Baghdasaryan
**Repository:** [github.com/David-Gevorgian/smart-building-occupancy-ml](https://github.com/David-Gevorgian/smart-building-occupancy-ml)
**Course:** Algorithms and Programming Systems (Machine Learning), French University in Armenia (UFAR), 2026–2027

---

## Problem

> Given the temperature, humidity, light and CO₂ of a room right now, can we tell whether someone is in it, without a
> camera, and can one model do this for a room it has never seen?

| Task | Type | Target |
|---|---|---|
| 1 | Binary classification, one model per dataset | `occupancy` = 1 if at least one person is in the room in a 5-minute slot |
| 2 | Binary classification, **one universal model** | the same target, tested on a building that was not in the training data |
| 3 | PCA + K-Means (appendix) | none: do the sensor readings form natural "occupied" and "empty" groups? |

---

## Key Findings

- **One model for any room works.** Trained on four strong datasets and tested on the fourth building it had never
  seen (leave-one-building-out), the universal Logistic Regression reaches a **mean test F1 of 0.861** (balanced accuracy
  0.927), against **0.922** for models trained inside each building.
- **Light is the strongest sensor.** Light alone gives test F1 0.993 (UCI), 0.924 (Munich), 0.904 (ROBOD) and 0.854 (Graz).
  In the universal model, shuffling light lowers F1 by 0.50; humidity, CO₂ and temperature add much less.
- **Combining sensors helps where no single sensor is enough:** +0.181 F1 in Aalborg and +0.119 in Aalto. Where light
  already separates the classes (UCI, ROBOD, Munich) fusion adds nothing.
- **The sensors see more than the timetable.** Inside weekday working hours the hour-of-day baseline drops to chance
  (balanced accuracy 0.500 in ROBOD, Aalborg, Graz and OU44), while the sensor models keep 0.770-0.896.
- **Simple models transfer best.** Inside one building the Decision Tree wins in all seven datasets; across buildings,
  the strongly regularised Logistic Regression is best (0.861), ahead of Naive Bayes (0.829), the tree (0.816), KNN
  (0.735) and the MLP (0.733).
- **Weak data stays out of the universal model.** Aalborg (F1 0.772), Aalto (balanced accuracy 0.705) and OU44 (F1 0.737,
  below its own hour baseline of 0.748) fail the strength rule; their own results are still reported.

| Building it had never seen | Universal model F1 | Own model F1 (building seen) | Hour-of-day baseline F1 |
|---|---|---|---|
| UCI (Belgium) | **0.980** | 0.993 | 0.928 |
| ROBOD (Singapore) | **0.905** | 0.896 | 0.722 |
| Graz (Austria) | **0.847** | 0.875 | 0.746 |
| Munich (Germany) | **0.713** | 0.925 | 0.721 |
| **Mean** | **0.861** | **0.922** | 0.779 |

---

## Dataset

Seven independently published datasets, **20 rooms in 6 countries**, all downloaded by code (Part I, 3.1) and saved in
`data/occupancy_data_raw.zip`, so the notebook never needs the internet.

| Dataset | Rooms | Sensors | Labels from | Source (licence) |
|---|---|---|---|---|
| UCI Occupancy Detection (Candanedo & Feldheim, 2016) | 1 office, Belgium | T, RH, light, CO₂ | photos | UCI ML Repository (CC BY 4.0) |
| ROBOD (Tekler et al., 2022) | 5 rooms, Singapore | T, RH, light, CO₂ | camera | GitHub ideas-lab-nus/robod (none published) |
| Aalborg six offices (Melgaard et al., 2024) | 6 offices, Denmark | T, light, CO₂ | camera + YOLOv5 | Zenodo 10673763 (CC BY 4.0) |
| Graz offices (Siegl et al., 2024) | 2 offices, Austria | T, RH, light, CO₂ | manual image labels | Zenodo 11573783 (AGPL-3.0) |
| Aalto ventilation lab (Mikala, Xu & Huotari, 2026) | 1 lab, Finland | T, RH, CO₂ | camera / manual | Zenodo 18299691 (CC BY 4.0) |
| OU44 (ASHRAE Global Occupant Behavior Database, study 04) | lecture room + 2 study zones, Denmark | T, RH, light, CO₂ | door cameras (counts) | Figshare 16920118 (none published) |
| Munich offices (Banihashemi et al., 2024) | 2 offices, Germany | T, RH, light, CO₂ | entered by the occupants | Mendeley Data v7kw9ycccp v2 (CC BY 4.0) |

- **986,765** raw rows; **691,164** recorded 5-minute slots after aggregation, of which **461,498** are labelled.
- Occupied share per dataset: 12.4% (Aalborg) to 53.9% (Aalto); 5.4% to 71.1% per room.
- **Model inputs:** `temperature`, `humidity`, `light_log` = log(1 + lux), `co2`; derived `co2_change_15min` and
  `humidity_ratio` are tested in experiments.
- **Not used as inputs (data leakage):** `occupant_count` (the label is made from it), ROBOD lighting/plug/cooling energy,
  the Aalborg light switch and the Aalto ventilation airflow (all caused directly by the occupants).
- No camera image is a model input. Several datasets used cameras to make their labels, so the claim is "less invasive
  than cameras", not "fully private".

---

## Workflow

**Part I: Data** Data sources → Collection by code → Understanding → Cleaning → 5-minute grid and feature engineering →
Quality checks → EDA → Findings

**Part II: Machine learning** Problem definition → Leakage audit → Chronological train/validation/test split per room →
Pipelines → Baselines and five algorithms → Tuning on validation days → Evaluation → Experiments (single sensors vs
fusion, time vs sensors, rooms, clock check) → Best model → Interpretation → **Universal model with
leave-one-building-out** → Saving → Website

---

## Data Cleaning

- **0** exact duplicates. 168 rows (Aalborg 144, Graz 24) share a local time only because of the daylight-saving change;
  a UTC-based key keeps them apart, so no true duplicate remains.
- **72** empty rows at the end of an Aalborg file removed; **6** readings outside the valid physical ranges set to missing.
- **1,260** readings from frozen sensors (no change for 6 hours: Graz 1,080, OU44 180) set to missing; labels kept.
- **Outliers kept on purpose** (IQR rule): many of them are occupied periods (for example 88% of Graz CO₂ outliers), so
  they are real signal, not errors. The log transform limits the influence of extreme light values.
- **Labels are never filled:** 43.2% of Aalborg's recorded slots have no label and stay unlabelled.
- Short sensor gaps (≤ 15 minutes) are forward-filled with past values and flagged (≤ 0.26% of labelled slots, Appendix A).
- Timestamps converted to local time; the ROBOD indoor clock is shifted by +8 h based on evidence in the data (checked in
  Experiment E).

## Preprocessing (inside scikit-learn pipelines)

- Chronological split **per room by whole days**: first 70% train, next 15% validation, last 15% test (UCI at fixed dates).
  Appendix H shows what a random split would have shown.
- `StandardScaler` inside a `Pipeline` for Logistic Regression, KNN and the MLP, so it is fitted on training rows only.
- `class_weight="balanced"` tested as a hyperparameter for the imbalanced classes; no SMOTE (it breaks the time order).
- Rows missing a measured feature are left out (0.03% to 5.77% per dataset) so every model is tested on the same rows.

---

## Models

| Baselines | Course algorithms | Unsupervised (appendix) |
|---|---|---|
| Majority class | Logistic Regression | PCA |
| Hour-of-day schedule | Decision Tree | K-Means |
| | K-Nearest Neighbours | |
| | Gaussian Naive Bayes | |
| | MLP (neural network) | |

Every model is tuned with a small grid on the **validation days** (F1 for the occupied class), refitted on train +
validation, and tested once on the test days. The best model is chosen by a rule, not by one number: every algorithm within
0.02 of the best validation F1 is shortlisted, and the most interpretable and stable one is taken.

### Test F1 per dataset (one model per dataset, four sensors)

| Model | UCI | ROBOD | Aalborg | Graz | Aalto | OU44 | Munich |
|---|---|---|---|---|---|---|---|
| Baseline: majority class | 0.000 | 0.000 | 0.000 | 0.000 | 0.779 | 0.689 | 0.000 |
| Baseline: hour of day | 0.928 | 0.722 | 0.609 | 0.746 | 0.779 | 0.748 | 0.721 |
| Logistic Regression | 0.995 | 0.860 | 0.764 | 0.862 | 0.836 | 0.723 | 0.906 |
| **Decision Tree (selected)** | **0.993** | **0.896** | **0.772** | **0.875** | **0.845** | **0.737** | **0.925** |
| KNN | 0.991 | 0.871 | 0.759 | 0.856 | 0.850 | 0.729 | 0.843 |
| Gaussian Naive Bayes | 0.995 | 0.834 | 0.725 | 0.854 | 0.847 | 0.723 | 0.910 |
| MLP | 0.696 | 0.899 | 0.775 | 0.874 | 0.841 | 0.732 | 0.872 |

The Decision Tree is selected in all seven datasets: it is within 0.02 of the best validation F1, readable and the most
stable over time. The MLP is slightly better on test in ROBOD and Aalborg, but collapsed on UCI's test days.

### The universal model (section 5.9)

1. **Strength rule:** a dataset teaches the universal model only if its own model has test F1 ≥ 0.80, balanced accuracy
   ≥ 0.75 and beats the hour-of-day baseline. Kept: **UCI, ROBOD, Graz, Munich**.
2. At most **5,000 rows per building**, so no building dominates.
3. **Leave-one-building-out:** train on three buildings, test on the fourth; tuning uses the validation days of the
   held-out building, the test days are used once.

| Algorithm | Mean validation F1 | Mean test F1 (never-seen building) |
|---|---|---|
| **Logistic Regression (C = 0.01, balanced)** | **0.808** | **0.861** |
| Gaussian Naive Bayes | 0.764 | 0.829 |
| Decision Tree | 0.733 | 0.816 |
| KNN | 0.707 | 0.735 |
| MLP | 0.709 | 0.733 |

Per-room normalisation (CO₂ above the room's empty level) was also tested: it does not help Logistic Regression (0.858)
and would need several days of data from every new room, so the raw readings are used.

---

## Interpretation

- **Universal model coefficients** (per +1 standard deviation): light **+2.51** (odds × 12.3), humidity +0.68, CO₂ +0.58,
  temperature +0.16. All signs agree with the physics: more light, more water vapour and more CO₂ mean "more likely
  occupied". Permutation importance (F1 drop when shuffled): light 0.50, humidity 0.025, CO₂ 0.002.
- **Per-dataset trees:** light dominates in UCI, Munich, Graz and ROBOD; CO₂ matters as well in Aalborg (0.36) and Graz
  (0.22), and is the main signal in Aalto, which has no light sensor.
- **Error analysis:** most errors happen around arrivals and departures (64-69% of errors within 15 minutes of a label
  change in Aalborg, Graz and Aalto), because CO₂ and temperature react with a delay. False alarms dominate, so the models
  keep a room "occupied" a little too long. OU44's errors are spread over whole periods, which fits its doubtful labels.
- **Munich is the hardest building for the universal model:** almost every occupied slot is found (recall 0.997), but
  with many false alarms (precision 0.555). Its own model, which knows the building, reaches 0.925.

## PCA and K-Means (Appendix G)

Two principal components keep 85.4% (UCI), 61.5% (ROBOD) and 76.0% (Graz) of the variance. K-Means with k = 2, without
labels, finds groups that match occupied/empty with test F1 0.716 (UCI), 0.665 (ROBOD) and 0.818 (Graz): the classes are
partly visible in the raw sensor space, but supervised models are clearly better.

---

## Limitations

- The universal model was tested on four buildings only (offices, lecture rooms and labs in Belgium, Singapore, Austria
  and Germany); homes, schools and other climates were not tested.
- It needs all four readings, including light. Without light, one model for different buildings is much weaker.
- The labels were made in seven different ways (photos, cameras, manual image labels, door counts, the occupants' own
  entries), so part of the differences between datasets comes from the labels.
- Short test periods in some rooms (UCI 3 days); the ROBOD +8 h clock shift is an assumption; Munich has no real dates.
- Consecutive 5-minute slots are not independent, so row counts overstate the amount of evidence.
- The website is a prototype and is not connected to real sensors.

## Future Work

- Collect data from more building types (homes, schools) and climates, and test the universal model there.
- Add a short calibration period for a new room, to adapt the decision threshold (the Munich problem).
- Use CO₂ change and a short history of readings in the website, for rooms without a light sensor.
- Connect the website to live sensors and retrain automatically when new labelled data arrive.

---

## Website

`webapp/` is the website of the project. It loads **one** saved model, `models/universal_occupancy_model.joblib`, so there
is no dataset to choose.

- **Live detector:** move the four sliders; the model answers at once with Occupied / Empty, a probability gauge and a
  room drawing. **"Why?"** shows how much each reading pushes towards occupied or empty, and **"Show the calculation"**
  writes out the Logistic Regression formula with the real numbers.
- **Real moments:** 12 real readings from held-out test days with their true labels; ask the model and compare.
- **Evidence:** the leave-one-building-out results, the five algorithms and the strength rule.
- **How it was built:** the steps from raw files to the page.

![Home](figures/website/1_top.png)
![Live detector](figures/website/2_detector.png)
![Real moments](figures/website/3_real_moments.png)
![Evidence](figures/website/4_evidence.png)

```
pip install -r requirements.txt
python webapp/app.py
```

Then open `http://127.0.0.1:8000` (on a Mac use `python3` and `pip3`). With Docker:

```
docker build -t occupancy-detector .
docker run -p 8000:8000 occupancy-detector
```

---

## Repository Structure

```
├── smart_building_occupancy.ipynb   # full analysis with explanations and outputs (Part I + Part II)
├── smart_building_occupancy.py      # the same code as a plain Python script
├── data/
│   └── occupancy_data_raw.zip       # raw files of all seven datasets (unpacked by the notebook into data/raw/)
├── figures/
│   ├── part1/                       # EDA figures
│   ├── part2/                       # model figures (ROC curves, confusion matrices, universal model, ...)
│   └── website/                     # screenshots of the website
├── results/
│   ├── part1/                       # Part I tables (cleaning log, missing values, correlations, ...)
│   └── part2/                       # Part II tables (all model results, universal model, quality checks, ...)
├── models/
│   ├── universal_occupancy_model.joblib      # ONE model for any room (used by the website)
│   ├── universal_occupancy_model_metadata.json
│   ├── best_occupancy_model.joblib           # the seven dataset-specific models
│   └── best_occupancy_model_metadata.json
├── webapp/                          # Flask website: app.py, templates/, static/
├── Dockerfile                       # runs the website in a container
├── requirements.txt                 # Python packages and versions
├── .dockerignore
└── .gitignore
```

## How to Run

**In Google Colab:** click the **Open in Colab** button at the top. The setup cell at the start of the notebook downloads
this repository, so you can run everything with *Runtime → Run all*.

**On your computer:** requires Python 3.12 or newer. Download the project and open a terminal in its folder:

```
git clone https://github.com/David-Gevorgian/smart-building-occupancy-ml.git
cd smart-building-occupancy-ml
pip install -r requirements.txt
jupyter notebook smart_building_occupancy.ipynb
```

Or run the script version:

```
python smart_building_occupancy.py
```

Part I takes about 2 minutes and Part II about 20 minutes. The raw data come from `data/occupancy_data_raw.zip`, so
nothing is downloaded. With `random_state = 42` everywhere, a run reproduces the numbers above. The saved models must be
loaded with the scikit-learn version that saved them (1.10.0, pinned in `requirements.txt`); re-running the notebook saves
new models for your version.

Main libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `requests`, `joblib`. The website uses `flask`.
