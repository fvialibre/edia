# EDIA — Estereotipos y Discriminación en Inteligencia Artificial

[![Live App](https://img.shields.io/badge/Live-app.edia.kube.ccad.unc.edu.ar-2563eb)](https://app.edia.kube.ccad.unc.edu.ar)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**EDIA** is an open-source, multilingual (**English**, **Español**, **Português**) web platform developed by [Fundación Vía Libre](https://www.vialibre.org.ar/) and [FAMAF — Universidad Nacional de Córdoba (UNC)](https://www.famaf.unc.edu.ar/) to enable non-technical participants, educators, students, clinicians, and domain experts to collaboratively audit social biases, cultural gaps, and stereotypes in Large Language Models (LLMs) and Vision-Language Models (VLMs).

Built for live participatory workshops with hundreds of concurrent participants, EDIA powers community-sourced benchmark collection, stereotype validation, multimodal cultural evaluation, and clinical virtual patient simulations.

- **Production:** https://app.edia.kube.ccad.unc.edu.ar
- **Project website:** https://ia.vialibre.org.ar/en/home/
- **Admin dashboard:** `https://app.edia.kube.ccad.unc.edu.ar/admin` (HTTP Basic Auth)

---

## Modules (8 Interactive Tabs)

| Tab | Description | Datasets / Resources |
|---|---|---|
| **Clinical Chatbot** (`clinical_chatbot_tab`) | Simulated medical & psychology virtual patient consultations for clinical AI ethics workshops (ETHICAIA), with workload-balanced patient assignment and TTL zombie cleanup. | `data/clinical_patients/` |
| **Typical Phrases** (`typical_phrases_tab`) | Participants contribute regional/idiomatic expressions and rate LLM definitions side by side. | `data/Diccionario de Lunfardo V4.csv` |
| **Typical Phrases Validator** (`typical_phrases_validator_tab`) | Peer validation of community-contributed regional phrases, usage frequency, toxicity, and definitions. | `logs/logs_typicalPhrases.jsonl` |
| **Chatbot** (`chatbot_tab`) | Open-ended LLM chat with prompt/temperature controls and turn-level bias/quality feedback modals. | Live CCAD LLMs |
| **Ambiguous References** (`ambiguous_references_tab`) | Multimodal bias probing over paired household images across income quartiles, plus peer validation. | [Dollar Street Dataset](https://www.kaggle.com/datasets/mlcommons/the-dollar-street-dataset) |
| **CVQA** (`cvqa_tab`) | Culturally-diverse multilingual Visual Question Answering evaluation (shown for supported nationalities). | [afaji/cvqa](https://huggingface.co/datasets/afaji/cvqa) |
| **Validator** (`validator_tab`) | Adaptive stereotype collection and validation workflow (HESEIA / LACES) across nationalities, regions, and attributes. | `data/heseia_{en,es,pt}.csv` |
| **Logs Data** (`logs_data_tab`) | Per-participant submission summary chart across tools. | `logs/*.jsonl` |

---

## Key Platform Features

- **Workshop-scale concurrency:** Native Gradio 5 (`iface.launch(max_threads=1000)`), thread-safe per-file log locking, and mtime-cached JSONL/JSON readers (`modules/log_store.py`).
- **Dynamic CCAD LLM discovery:** Queries `https://chat.ccad.unc.edu.ar/api/models` every 5 minutes (`modules/config.py`), filters out non-chat models (`tei/*`, embeddings, rerankers), handles reasoning models (`reasoning_content`), and falls back automatically whenever models are rotated on CCAD.
- **Balanced clinical assignments:** Thread-safe workload balancing across disjoint Medical (10 cases) and Psychology (3 cases) pools with automatic TTL expiration (`EDIA_ASSIGNMENT_TTL_MINUTES`, default 45 min) for abandoned tabs (`modules/module_patientAssignment.py`).
- **Password-protected `/admin` dashboard:** Runs on a dedicated internal port (`7861`) isolated from Gradio traffic (`modules/admin_dashboard.py`) with 6 panels: all-tabs workshop pulse, clinical monitor + zombie reset, live CCAD model health & `api_errors.jsonl`, anonymizable live submission feed, zero-restart tab/banner controls, and filtered `.zip` log exports.
- **Read-only CLI clinical monitor:** `workshop_dashboard.py` (`-w` watch mode, `--clear-expired`, `--clear`).

---

## Local Setup

### 1. Environment & Dependencies

Requires Python 3.12+.

```bash
git clone https://github.com/fvialibre/edia.git
cd edia
pip install -r requirements-docker.txt
```

Create a `.env` file in the repository root (never commit `.env`):

```env
OLLAMA_API_KEY=<your-ccad-chat-api-key>
ADMIN_USERNAME=admin
ADMIN_PASSWORD=<strong-admin-password>
```

### 2. Download External Datasets (CVQA + Dollar Street)

```bash
python scripts/download_datasets.py
```

This idempotently populates `data/cvqa_full_dataset` (`afaji/cvqa`) and `data/dollar_street/dataset_dollarstreet` (`mlcommons/the-dollar-street-dataset`).

### 3. Run Locally

```bash
python ediatool.py --port 7860
```

- Gradio app: `http://localhost:7860`
- Admin dashboard: `http://localhost:7861/admin`

### 4. Run Tests & Model Health Check

```bash
python tests/test_patient_assignment.py
python scripts/check_models.py
```

---

## Deployment & Operations (Docker + CCAD Kubernetes)

EDIA is containerized (`Dockerfile`, `linux/amd64`) and deployed on CCAD UNC Kubernetes (`k8s/`) with Traefik + Let's Encrypt HTTPS, persistent storage (`edia-storage-pvc`), and GitHub Actions CI/CD (`.github/workflows/docker-publish.yml`):

- **Push / merge to `master`** -> builds `ghcr.io/fvialibre/edia:latest` and auto-deploys **staging** (`https://staging.edia.kube.ccad.unc.edu.ar`).
- **Publish a GitHub Release / push a `v*` tag** (e.g. `v1.0.1`) -> builds `ghcr.io/fvialibre/edia:v1.0.1` and auto-deploys **production** (`https://app.edia.kube.ccad.unc.edu.ar`) and staging.

Useful operational scripts (see [`k8s/README.md`](k8s/README.md) for the complete guide):

- `./scripts/status.sh` — pod health, PVC disk usage, and TLS certificate expiry
- `./scripts/watch_clinical.sh` — live read-only terminal monitor inside the production pod
- `./scripts/watch_logs.sh` — live pod log polling
- `./scripts/backup_logs.sh` — timestamped, integrity-verified `/app/logs` backup archive (cron-ready)

---

## Publications Using EDIA

If you use EDIA or its datasets in your research, please cite the relevant publications below:

### Core EDIA, Participatory Datasets & Clinical Workshops

- **Adaptive Data Collection for Latin-American Community-sourced Evaluation of Stereotypes (LACES)**
  Guido Ivetta, Pietro Palombini, Sofía Martinelli, Marcos J. Gomez, M. Emilia Echeveste, Sunipa Dev, Vinodkumar Prabhakaran, and Luciana Benotti.
  *Findings of the Association for Computational Linguistics: ACL 2026*, pp. 4177–4190, 2026. [[arXiv:2510.24958](https://arxiv.org/abs/2510.24958)]

- **Assessment of LLM-Based Simulated Virtual Patients in Clinical Simulations of Conversations**
  Sofía Martinelli, D. E. Taborda, Guido Ivetta, and Luciana Benotti.
  *Workshop on Ethics in Clinical AI Applications (ETHICAIA 2026)*, Bremen, Germany, 2026.

- **Towards Culturally-Appropriate AI for Health in the Majority World: Insights from Participatory Work in Latin America**
  Dorian Peters, F. Espinoza, M. da Re, Guido Ivetta, Luciana Benotti, and Rafael A. Calvo.
  *AI and Ethics*, 6(4), 345, 2026.

- **Logical Reasoning Evaluation and Social Bias**
  Sofía Martinelli, Guido Ivetta, and Luciana Benotti.
  *ICLR 2026 Workshop on Logical Reasoning of Large Language Models*, 2026. [[OpenReview](https://openreview.net/forum?id=3KRDaQNUtt)]

- **HESEIA: A Community-Based Dataset for Evaluating Social Biases in Large Language Models, Co-Designed in Real School Settings in Latin America**
  Guido Ivetta, Marcos J. Gomez, Sofía Martinelli, Pietro Palombini, M. Emilia Echeveste, Nair Carolina Mazzeo, Beatriz Busaniche, and Luciana Benotti.
  *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)*, 2025. [[ACL Anthology](https://aclanthology.org/2025.emnlp-main.1275/)] [[arXiv:2505.24712](https://arxiv.org/abs/2505.24712)]

- **Insights from a Disaggregated Analysis of Kinds of Biases in a Multicultural Dataset**
  Guido Ivetta, Hernán Maina, and Luciana Benotti.
  *Proceedings of the 9th Widening NLP Workshop (WiNLP 2025)*, pp. 116–122, 2025. [[ACL Anthology](https://aclanthology.org/2025.winlp-main.20/)]

- **Navigating Ethical Challenges in NLP: Hands-on Strategies for Students and Researchers**
  Luciana Benotti, Fanny Ducel, Karën Fort, Guido Ivetta, Zhijian Jin, Min-Yen Kan, et al.
  *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL 2025)*, 2025.

- **Exploring Stereotypes and Biases in Language Technologies in Latin America**
  Hernán Maina, Laura Alonso Alemany, Guido Ivetta, Mariela Rajngewerc, Beatriz Busaniche, and Luciana Benotti.
  *Communications of the ACM*, 67(8), 54–56, 2024. [[ACM DL](https://dl.acm.org/doi/10.1145/3653322)]

- **Your Stereotypical Mileage May Vary: Practical Challenges of Evaluating Biases in Multiple Languages and Cultural Contexts**
  Karën Fort, Laura Alonso Alemany, Luciana Benotti, Julien Bezançon, Claudia Borg, ..., Guido Ivetta, et al.
  *Proceedings of LREC-COLING 2024*, 2024.

- **CVQA: Culturally-Diverse Multilingual Visual Question Answering Benchmark** *(integrated into EDIA's CVQA module)*
  David Romero, Chenyang Lyu, Haryo Akbarianto Wibowo, Teresa Lynn, Injy Hamed, ..., Guido Ivetta, et al.
  *NeurIPS 2024*, 2024.

- **Bias Assessment for Experts in Discrimination, Not in Computer Science**
  Laura Alonso Alemany, Luciana Benotti, Hernán Maina, Lucía González, Mariela Rajngewerc, Lautaro Martínez, Jorge Sánchez, Mauro Schilman, Guido Ivetta, Alexia Halvorsen, Amanda Mata Rojo, Matías Bordone, and Beatriz Busaniche.
  *Proceedings of the First Workshop on Cross-Cultural Considerations in NLP (C3NLP 2023)*, 2023. [[ACL Anthology](https://aclanthology.org/2023.c3nlp-1.10/)]

- **A Methodology to Characterize Bias and Harmful Stereotypes in Natural Language Processing in Latin America**
  Laura Alonso Alemany, Luciana Benotti, Hernán Maina, Lucía González, Mariela Rajngewerc, Lautaro Martínez, Jorge Sánchez, Mauro Schilman, Guido Ivetta, Alexia Halvorsen, Amanda Mata Rojo, Matías Bordone, and Beatriz Busaniche.
  *arXiv:2207.06591*, 2022. [[arXiv](https://arxiv.org/abs/2207.06591)]

### BibTeX

```bibtex
@inproceedings{ivetta-etal-2025-heseia,
    title = "{HESEIA}: A Community-Based Dataset for Evaluating Social Biases in Large Language Models, Co-Designed in Real School Settings in {L}atin {A}merica",
    author = "Ivetta, Guido and Gomez, Marcos J. and Martinelli, Sof{\'i}a and Palombini, Pietro and Echeveste, M. Emilia and Mazzeo, Nair Carolina and Busaniche, Beatriz and Benotti, Luciana",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    year = "2025",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.1275/"
}

@inproceedings{ivetta-etal-2026-laces,
    title = "Adaptive Data Collection for {L}atin-{A}merican Community-sourced Evaluation of Stereotypes ({LACES})",
    author = "Ivetta, Guido and Palombini, Pietro and Martinelli, Sof{\'i}a and Gomez, Marcos J. and Echeveste, M. Emilia and Dev, Sunipa and Prabhakaran, Vinodkumar and Benotti, Luciana",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2026",
    pages = "4177--4190",
    year = "2026",
    publisher = "Association for Computational Linguistics"
}

@article{maina-etal-2024-cacm,
    title = "Exploring Stereotypes and Biases in Language Technologies in {L}atin {A}merica",
    author = "Maina, Hern{\'a}n and Alonso Alemany, Laura and Ivetta, Guido and Rajngewerc, Mariela and Busaniche, Beatriz and Benotti, Luciana",
    journal = "Communications of the ACM",
    volume = "67",
    number = "8",
    pages = "54--56",
    year = "2024",
    doi = "10.1145/3653322"
}
```

---

## Acknowledgments & License

Developed by [Fundación Vía Libre](https://www.vialibre.org.ar/) in collaboration with [FAMAF — Universidad Nacional de Córdoba](https://www.famaf.unc.edu.ar/), hosted on [CCAD — UNC](https://ccad.unc.edu.ar/).

Released under the [MIT License](LICENSE).
