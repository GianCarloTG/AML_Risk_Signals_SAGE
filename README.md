# Money Laundering Detection Enriched with Risk Signals Using GraphSAGE

This repository contains the implementation of a framework for detecting money laundering activities using **GraphSAGE** enriched with **risk signals**.  
The framework leverages **PyTorch** and **Apache Spark** for scalable training and evaluation.

---

## 📌 Framework Overview
![Framework Overview](figures/4.%20Architecture.png)

---

## ⚙️ Requirements
- Python 3.9  
- PyTorch  
- Apache Spark  

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/GianCarloTG/AML_Risk_Signals_SAGE.git 
cd AML_Risk_Signals_SAGE
```

### 2. Run the setup and experiments
```bash
sh spark-env.sh
```
## 3. Run the scripts locally using:
```bash
sh spark-local.cmd
```
Scripts inside the src/ folder can be executed all at once,
but it is recommended to run them in batches (grouped by their leading number).

The experiments are based on the IBM AML Transactions Dataset, available on Kaggle:
[Dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)