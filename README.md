# End-to-End Post-Harvest Crop Loss Risk & Extension Decision-Support Pipeline (Uganda)

**Author / Access Number:** `B35465`  
**Programme:** Master of Science in Data Science and Analytics, Uganda Christian University (UCU)  
**Target Stakeholder:** District Agriculture Officer (DAO), Local Government Production Department, Uganda  
**Policy Alignment:** UN SDG 1 (No Poverty), UN SDG 8 (Decent Work & Economic Growth), Uganda NDP IV (2025/26–2029/30)

---

## 1. Project Description & Executive Summary
Post-harvest crop losses (PHL) erode smallholder farm incomes and constrain agro-industrial raw material supply across East Africa. This CRISP-DM pipeline integrates **4,490 cleaned Food and Agriculture Organization (FAO) Food Loss and Waste (FLW) records** across seven East African nations with **605 peer-reviewed abstracts retrieved via the OpenAlex API** to benchmark crop- and stage-specific spoilage risks and power an interactive Streamlit decision-support tool (`app.py`) for District Agriculture Officers.

### Key Empirical Findings
1. **Perishability Multiplies Spoilage Risk 4×:** Horticulture (`mean = 13.82%`, `median = 10.20%`) and Roots/Tubers (`mean = 12.19%`, `median = 9.60%`) incur roughly four times higher losses than Cereals (`mean = 3.20%`, `median = 2.00%`; Kruskal-Wallis $H = 442.84, p < 0.0001$).
2. **Measurement Method Confounding Explains Uganda's Raw Gap:** While Uganda's unadjusted average (`2.99%`) appears lower than regional neighbors (`3.92%`), 99% of Ugandan observations are cereal-dominated modelled estimates. Once a cluster-robust Gamma GLM controls for measurement methodology (`Modelled Estimates` report `57.4%` lower losses than field surveys, $p < 0.0001$), Uganda's baseline difference disappears ($\exp(\beta) = 1.022, p = 0.7864$), while Roots/Tubers experience a `+30.1%` multiplicative post-harvest interaction spike ($p < 0.0001$).
3. **Multimodal NLP Fusion Delivers Major Predictive Lift:** Combining NMF topic probabilities and risk-vs-solution framing indices from 605 OpenAlex abstracts with structured FAO predictors lifts hold-out $R^2$ from `0.3833` (`RMSE = 3.2949%`, `MAE = 1.3681%`) to **`0.4616`** (**`RMSE = 3.0786%`**, **`MAE = 1.0597%`**).

---

## 2. Data Sources, Governance & Collection Dates
* **Structured Dataset (FAO Food Loss and Waste Database):**
  * **Source:** FAO FLW Platform (`https://www.fao.org/platform-food-loss-waste/flw-data/en/`), covering 7 East African countries (Uganda, Kenya, Tanzania, Rwanda, Burundi, Ethiopia, and Malawi) across 2000–2024.
  * **Collection Date:** December 2026 (`N = 4,490` cleaned records after deduplication, unit harmonization, and bounding $0 < Y \le 100$).
* **Unstructured Text Corpus (OpenAlex Academic Works API):**
  * **Source:** OpenAlex REST API (`https://api.openalex.org/works`), queried programmatically across 13 crop and regional keywords (`Maize`, `Tomatoes`, `Rice`, `Cassava`, `Beans`, `Sorghum`, `Bananas`, `General`, `Uganda`, `Grain`, `Millet`, `Potatoes`, `Wheat`).
  * **Collection Date:** December 2026 (`N = 605` unique abstracts; average cleaned length = `141.0` tokens).
* **Privacy & Confidentiality Compliance:** All datasets consist exclusively of public, country-level aggregate statistics and open-access bibliographic abstracts. Zero personally identifiable information (PII), confidential records, credentials, or API keys are stored or uploaded in this repository.

---

## 3. Software Environment & Reproducibility (Random Seeds)
* **Operating System & Runtime:** Windows 11 / Python `3.11+` (compatible with Python `3.10–3.14`)
* **Core Libraries:** `numpy>=1.26.0`, `pandas>=2.1.0`, `scipy>=1.11.0`, `statsmodels>=0.14.0`, `scikit-learn>=1.4.0`, `matplotlib>=3.8.0`, `seaborn>=0.13.0`, `joblib>=1.3.0`, `requests>=2.31.0`, `streamlit>=1.32.0`
* **Deterministic Random Seeds:** All stochastic operations use **`random_state = 42`** (`np.random.seed(42)`), including:
  * Leakage-free entity partitioning: `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` grouped by `country_commodity` (56 train groups / 14 hold-out test groups).
  * Cross-validation & ML estimators: `GroupKFold(n_splits=5)`, `RandomForestRegressor(..., random_state=42)`, `HistGradientBoostingRegressor(..., random_state=42)`, `RandomizedSearchCV(..., random_state=42)`.
  * Topic discovery models: `NMF(n_components=5, init="nndsvda", random_state=42)` and `LatentDirichletAllocation(n_components=5, random_state=42)`.

---

## 4. Repository Structure
```text
├── B35465_Part_A.ipynb              # Executed Notebook 1: Acquisition, governance, cleaning, EDA & hypothesis tests
├── B35465_Part_B.ipynb              # Executed Notebook 2: GroupShuffleSplit, Gamma GLM, diagnostics, ML, tuning & ablation
├── B35465_Part_C.ipynb              # Executed Notebook 3: TF-IDF, NMF vs. LDA topic discovery, framing & multimodal fusion
├── src/
│   ├── data_preprocessing.py        # Modular data cleaning, governance checks & feature engineering script
│   └── train_evaluate.py            # Modular model training, GroupKFold validation & evaluation script
├── app.py                           # Interactive Streamlit decision-support web application for DAOs
├── B35465_clean.csv                 # Cleaned East African FAO FLW dataset (4,490 rows)
├── B35465_text.csv                  # Cleaned OpenAlex agricultural abstracts corpus (605 documents)
├── B35465_hybrid_features.csv       # Fused structured + NMF topic & framing dataset
├── B35465_train_idx.npy             # Saved leakage-free training indices
├── B35465_test_idx.npy              # Saved leakage-free hold-out test indices
├── B35465_Stat_model.pkl            # Serialized cluster-robust Gamma GLM
├── B35465_ML_model.pkl              # Serialized Tuned Random Forest (structured)
├── B35465_recommended_model.pkl     # Serialized recommended model artifact
├── PartA_EDA_Overview.png           # Saved EDA & distribution diagnostic figure
├── PartB_Stat_Diagnostics.png       # Saved GLM residual & leverage diagnostic figure
├── PartB_Ablation_Study.png         # Saved feature ablation RMSE impact chart
├── PartC_Topic_Distribution.png     # Saved NMF topic distribution chart
├── B35465_Final_Report.pdf          # Executive technical & policy report
├── requirements.txt                 # Python dependency specification
├── .gitignore                       # Excludes cache files, virtual environments, and secrets
└── README.md                        # Project overview, methodology, seeds, and setup instructions