# Aventix Scarlett Real-Data KGRAG

A grounded **Knowledge Graph Retrieval-Augmented Generation (KGRAG)** pipeline and FastAPI service for analyzing real 3D optical point-cloud scans from the **Aventix Scarlett** microplate scanner and **Thermo Multidrop Combi** liquid dispenser.

The system converts raw 3D laser point clouds into physically calibrated per-well fluid volumes, runs deterministic laboratory quality-control (QC) checks, models all entities and run comparability fingerprints in a NetworkX knowledge graph, and serves strictly grounded answers verified against graph facts.

---

## Pictorial Representation (`images/`)

The `images/` directory contains 3D point-cloud visualizations illustrating the physical microplate scanning scenario—showing the scanned plate deck surface (dark slate), detected liquid meniscus surfaces inside the wells (blue), and anomalous/underfilled or empty wells (black) across multiple viewing angles:

### 1. Top-Angled 3D Point-Cloud Overview
![Top-angled 3D point-cloud overview of the 96-well plate](images/Screenshot%202026-12-07%20144829.png)
*High-angle 3D view of a 96-well microplate showing the dark plate deck, blue liquid meniscus surfaces within filled wells, and two dark anomalous wells.*

### 2. Oblique Edge View (Deck vs. Meniscus Planes)
![Oblique edge 3D view showing vertical Z-separation](images/Screenshot%202026-12-07%20144848.png)
*Side-angled perspective highlighting the vertical Z-axis separation between the top plate rim/deck plane and the recessed liquid surfaces inside each well.*

### 3. Cross-Sectional Z-Height Profile
![Cross-sectional Z-height profile](images/Screenshot%202026-12-07%20144900.png)
*Side profile illustrating the depth layers captured by the dual-sensor scanner: the plate top surface (dark), the liquid column surface plane (blue), and lower/empty baseline points (black).*

### 4. Tilted Perspective of Well Depth & Anomalies
![Tilted perspective view showing well depth and dark anomalous wells](images/Screenshot%202026-12-07%20144907.png)
*Perspective view emphasizing the 3D cylindrical/conical well array, meniscus depth beneath the plate deck, and localized low/missing well signals.*

### 5. Overhead 8x12 Microplate Grid View
![Overhead 8x12 grid view highlighting two anomalous wells](images/Screenshot%202026-12-07%20144920.png)
*Top-down 8x12 plate layout clearly distinguishing normally dispensed wells (blue) from two dark faulty/missing wells targeted by deterministic QC verification.*

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| [aventix_kgrag_real.ipynb](aventix_kgrag_real.ipynb) | End-to-end interactive notebook covering point-cloud ingestion, physics-based volume estimation, QC verification, graph construction, visualizations, and grounded Q&A demos. |
| [app.py](app.py) | Production FastAPI backend exposing the full measurement, verification, CDE comparability, graph inspection, and grounded `/query` API. |
| [plan.md](plan.md) | Architectural specification for real-data adaptation, schema mapping, and deterministic QC rules (`RULE_1`–`RULE_9`). |
| [volume_calculation.md](volume_calculation.md) | Physics derivation for conical microplate geometry, Jurin's law capillary meniscus rise, and empty-plate subtraction. |
| [requirements.txt](requirements.txt) | Python dependencies for the FastAPI backend and pipeline. |
| `images/` | 3D point-cloud screenshots illustrating the plate, well fluid planes, and anomalous wells. |
| `dataset/` | Local read-only point-cloud dataset directory (`manifest.csv`, `wells.csv`, `scans/`, `empty_reads/`). |

---

## Core Pipeline Capabilities

1. **Dataset Discovery & Ingestion**
   - Automatically resolves `dataset/Point_cloud_dataset` (or `AVENTIX_DATASET_DIR`) containing `manifest.csv`, `wells.csv`, `scans/`, and `empty_reads/`.
2. **Point-Cloud Preprocessing & Dual-Sensor Fusion**
   - Crops cylindrical regions around each well's `(centre_x_mm, centre_y_mm)` coordinates (`r = 3.0 mm` for 96-well `AB0796`, `1.5 mm` for 384-well `EP384`).
   - Removes Z-axis laser scatter outliers beyond `3.0` standard deviations (`OUTLIER_SIGMA`).
   - Fuses `sensor = 2` (high-precision upper range) and `sensor = 1` (wide-range fallback) to extract fluid surface elevation.
3. **Empty-Plate Subtraction & Meniscus Physics**
   - Isolates empty well tips (`Z < 1.5 mm` for 96-well, `Z < 2.0 mm` for 384-well) to avoid conical sidewall bleed.
   - Integrates truncated-cone body volume (`r0=1.65, k=0.21` for 96-well; `r0=0.85, k=0.11` for 384-well) and applies Jurin's law meniscus correction using liquid-specific contact angles (`60°` for water, `45°` for DMSO).
   - Safely handles un-dispensed wells (`nominal_uL == 0`) without divide-by-zero errors.
4. **Instrument-Accurate Channel & Edge Mapping**
   - Maps **Thermo Multidrop Combi** dispenser nozzles along well **rows** (`Channel == Row`: 1–8 for 96-well, 1–16 for 384-well).
   - Flags perimeter wells separately so optical rim/meniscus edge artifacts are not misattributed to dispenser nozzle bias.
5. **Deterministic Verification Rules (`RULE_1`–`RULE_9`)**
   - `RULE_1`: `GRAVIMETRIC_DEVIATION` (`FAIL` when `|deviation vs gravimetric mean| > 15%`)
   - `RULE_2`: `CHANNEL_BIAS` (systematic nozzle shift relative to the scan's interior median baseline)
   - `RULE_3`: `BUBBLE_OR_MISREAD` (`WARNING` when point count `< 10`)
   - `RULE_4`: `PARTIAL_SCAN` (`WARNING` when fewer than 2 sensors return data)
   - `RULE_5`: `EDGE_EFFECT` (`WARNING` on perimeter wells exceeding deviation tolerance)
   - `RULE_6`: `BASELINE_ESTIMATED` (`WARNING` when no matching empty-read baseline exists)
   - `RULE_7`: `OVERFILL` (`FAIL` when fluid height exceeds well depth)
   - `RULE_8`: `STEP_REGRESSION` (`FAIL` when cumulative dispense volume decreases between fill steps)
   - `RULE_9`: `MISSING_WELL` (`FAIL` when zero fluid points or unmeasurable surface height occurs)
6. **Knowledge Graph & Comparability Determination Engine (CDE)**
   - Builds an in-memory `networkx.MultiDiGraph` connecting `Lab`, `Instrument`, `Liquid`, `Plate`, `EmptyRead`, `Run`, `Well`, `Measurement`, and `DispenserChannel` nodes.
   - Assigns each run a SHA-256 CDE fingerprint (`plate_type|liquid|layout|calibration_id`) to block invalid cross-protocol comparisons.
7. **Grounded RAG Query Layer & Hallucination Guard**
   - Traverses graph edges (`Plate -> HAS_WELL -> Well -> HAS_MEASUREMENT -> Measurement -> DISPENSED_BY_CHANNEL -> DispenserChannel`).
   - Optionally synthesizes natural-language answers via Groq (`openai/gpt-oss-120b` by default) and verifies every cited Measurement ID and numeric figure against retrieved graph facts before returning the response.

---

## Setup & Running Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(For notebook execution and visualizations, ensure `jupyter`, `matplotlib`, and `scipy` are also installed in your environment.)*

### 2. Optional Environment Configuration (`.env`)
Create a local `.env` file if you want LLM-synthesized natural-language responses via Groq. Never commit `.env` files or API keys.

```text
GROQ_API_KEY=your_private_key
MODEL=openai/gpt-oss-120b
AVENTIX_DATASET_DIR=dataset/Point_cloud_dataset
```

If `GROQ_API_KEY` is omitted (or `use_llm=false`), queries automatically fall back to deterministic graph-fact synthesis.

### 3. Run the Jupyter Notebook
Open [aventix_kgrag_real.ipynb](aventix_kgrag_real.ipynb) locally in Jupyter or VS Code and run all cells sequentially against your authorized local `dataset/` directory.

### 4. Start the FastAPI Backend
```bash
uvicorn app:app --reload
```

#### Available API Endpoints
- `GET /health` — dataset path, scan count, measurement count, and knowledge graph node/edge counts.
- `GET /measurements?plate=AB0796-B&status=FAIL&limit=100` — filtered well measurements (`plate`, `scan_id`, `status`, `well`, `limit`).
- `GET /summary?plate=EP384-A` — per-plate summary (`scans`, `wells`, `mean_uL`, `mean_abs_dev_pct`).
- `GET /comparability?run_a=W01&run_b=W02` — CDE comparability check between two runs using SHA-256 configuration fingerprints.
- `POST /query` — grounded KGRAG retrieval/Q&A with body `{"question": "Why was well B3 faulty on plate AB0796-B?", "use_llm": true}`.
- `GET /graph?node_type=Measurement&limit=1000` — inspect graph nodes and edges.

---

## Privacy & Data Handling

- Keep raw point-cloud source files (`dataset/`), `.env` credentials, and generated exports (`measurements.csv`, `measurements.html`) local and excluded from version control (configured in `.gitignore`).
- Treat all source CSV files as strictly read-only.
- Review executed notebook outputs and visualization artifacts before sharing outside authorized environments.
