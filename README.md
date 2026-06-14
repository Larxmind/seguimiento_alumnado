```markdown
# AI-Powered Student Early Warning & Retention System

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![AWS Region](https://img.shields.io/badge/AWS-eu--south--2%20(Madrid)-orange.svg)](https://aws.amazon.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the software core of an **Early Warning and Automated Retention System** tailored for online learning platforms (*e-learning*). The system predicts student churn probabilities within a dynamic 45-day window, uncovers root causes via Explainable AI (XAI), and automates empathetic, personalized rescue emails powered by Foundation Models (GenAI).

## 🚀 Key Features

* **Hybrid Ingestion Pipeline:** Synchronous ingestion and processing of structured CRM profiles (PostgreSQL/AWS RDS), semi-structured academic histories (MongoDB Atlas), and real-time frontend interaction logs (Apache Kafka).
* **Robust Out-Of-Time (OOT) Validation:** Zero *Temporal Data Leakage* achieved by using a strict chronological dataset split instead of traditional randomized partition splits.
* **Explainability Layer (XAI):** Implementation of **SHAP** (*Shapley Additive exPlanations*) values to break the model's "black box", auditing the exact weight of telemetry features (`dias_inactivo`, `total_clicks`) on every single user prediction.
* **Prescriptive Intervention (GenAI):** Automated orchestration via **Amazon Bedrock (Claude Haiku 4.5)** to draft hyper-personalized recovery emails based on individual SHAP failure vectors.
* **Dual Operating Interfaces:** An interactive Auditing Console built with **Gradio** alongside a high-level corporate dashboard engineered with **Flask**.

## 🏗️ Data Architecture & Infrastructure

The entire cloud infrastructure is unified and built under strict **GDPR compliance**, processing and storing user data natively within European Union boundaries.

```text
+--------------------------------------------------------------------------+
|                            DATA ARCHITECTURE                             |
|                       (Region: eu-south-2 Spain)                         |
+--------------------------------------------------------------------------+
|                                                                          |
|   [PostgreSQL on AWS RDS] -----------------+                             |
|   (Profiles & Relational CRM)              |                             |
|                                            v                             |
|   [MongoDB Atlas (Cloud NoSQL)] --------> [ETL Pipeline] -> [Dataset]     |
|   (History & Grades in JSON)               ^ (Python)       (Master CSV) |
|                                            |                             |
|   [Apache Kafka on Docker] ----------------+                             |
|   (Streaming Click Logs)                                                 |
|                                                                          |
+--------------------------------------------------------------------------+
AWS Bedrock CRIS: To ensure high availability and prevent data from leaving the EU, an AWS Cross-Region Inference (CRIS) policy is applied, dynamically routing requests inside the European endpoint pool (eu.claude...).

🛠️ Tech Stack
Core: Python 3.10+

Streaming & Events: Apache Kafka, Docker Compose

Databases: PostgreSQL (Amazon RDS), MongoDB Atlas

Machine Learning & XAI: Scikit-Learn (Random Forest), SHAP

Generative AI: boto3 SDK, Amazon Bedrock (Claude Haiku 4.5)

UI/Web: Gradio, Flask, HTML5/CSS3 (Marp for slide decks)

⚡ Quick Start & Installation
1. Clone the repository and boot local infrastructure
Bash
git clone [https://github.com/Larxmind/seguimiento_alumnado.git](https://github.com/Larxmind/seguimiento_alumnado.git)
cd seguimiento_alumnado
docker-compose up -d
2. Set up Python Virtual Environment
Bash
python -m venv env_academia
source env_academia/bin/activate  # On Linux/macOS
# env_academia\Scripts\activate   # On Windows
pip install -r requirements.txt
3. Run the Pipeline and Launch the Gradio Console
Bash
# Executes ETL steps and spins up the web interface
python scripts/app_gradio.py
⏱️ Methodological Rigor: Out-Of-Time Validation
Unlike traditional randomized train_test_split approaches that cause Temporal Data Leakage (allowing the model to "peek into the future" by learning from logs generated after the target window), this project implements an Out-Of-Time Validation strategy.

A blind window covering the last 45 days of the course is isolated as a strict test set, while the algorithm trains exclusively on past historical blocks. This process mirrors a real production environment where tomorrow's behavior remains completely hidden.

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
