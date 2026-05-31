# Bati Bank Credit Risk Scoring Model

This repository contains an end-to-end MLOps pipeline designed to build, track, and deploy a Credit Scoring Model for a Buy-Now-Pay-Later (BNPL) service in partnership with an e-commerce platform.

---

## Credit Scoring Business Understanding

### 1. Basel II Regulations & Model Interpretability
The Basel II Capital Accord sets international regulatory standards for risk measurement and capital adequacy in banking. Under the Internal Ratings-Based (IRB) approach, financial institutions like Bati Bank are permitted to use internal predictive models to estimate credit risk components, such as Probability of Default (PD). 

However, Basel II places strict emphasis on **Model Governance, Interpretability, and Auditability**. In a regulated financial context, a "black box" model is unacceptable for several reasons:
* **The Right to Explanation:** Regulatory frameworks mandate that banks must be able to explain the exact economic and behavioral reasons behind an adverse credit decision (e.g., rejecting an applicant or lowering a credit limit).
* **Capital Sufficiency Audits:** Risk teams and external auditors must inspect the internal mechanisms of the model to verify that capital reserves are calculated reliably and are not vulnerable to catastrophic, unexplained model shifts.
* **Preventing Algorithmic Bias:** Well-documented models ensure transparency, allowing risk managers to verify that the system does not introduce discriminatory biases based on proxy variables.

### 2. The Necessity and Risks of Proxy Target Variables
Because the raw eCommerce dataset lacks explicit historical loan performance metrics (such as historical default logs, 90-day delinquency markers, or charge-off flags), we must engineer a **Proxy Target Variable** using customer behavioral patterns—specifically **Recency, Frequency, and Monetary (RFM)** metrics and clustering techniques—to distinguish between "Good" (low risk) and "Bad" (high risk) borrowers.

While necessary to bootstrap a credit scoring system in an unlabeled environment, utilizing a proxy variable introduces significant business risks:
* **Target Mismatch (Basis Risk):** A customer with erratic shopping habits or declining engagement (low RFM score) might simply be shifting their purchases to a competitor, rather than presenting an actual risk of financial insolvency or credit default. 
* **Adverse Selection:** If our RFM proxy incorrectly flags high-spending but low-frequency users as "High Risk," Bati Bank risks turning away highly profitable credit applicants, artificially restricting loan portfolio growth.
* **Model Instability:** Behavioral patterns on an eCommerce platform can change rapidly due to seasonal promotions or UI shifts. A proxy model trained on these behaviors may fluctuate wildly compared to traditional credit models built on actual financial distress indicators.

### 3. Trade-offs: Interpretable vs. High-Performance Models
When choosing a modeling approach within a regulated financial framework, we face distinct trade-offs between a traditional Generalized Linear Model (GLM) and complex Ensemble methods:

| Criteria | Simple Interpretable Model (e.g., Logistic Regression with WoE) | High-Performance Model (e.g., Gradient Boosting / XGBoost) |
| :--- | :--- | :--- |
| **Explainability** | **Extremely High.** Features are transformed using Weight of Evidence (WoE), yielding a linear relationship with log-odds. Scorecards can easily translate coefficients into direct point systems. | **Low to Moderate.** Operates as a non-linear ensemble of decision trees. Requires secondary tools (like SHAP or LIME) to approximate explainability. |
| **Predictive Power** | **Moderate.** Struggles to automatically capture complex, non-linear feature interactions without manual, intensive feature engineering. | **High.** Exceptionally strong at capturing hidden non-linear relationships, multi-variable interactions, and patterns in tabular data. |
| **Regulatory Compliance** | **Seamless.** Fully aligns with Basel II minimum requirements for internal rating systems due to its predictability and mathematical simplicity. | **Challenging.** Requires extensive documentation, rigorous validation of SHAP stability, and may face strict resistance from conservative risk audit boards. |
| **Implementation** | **Simple.** Extremely fast inference times; easily embedded into legacy credit engines via lookup tables. | **Moderate.** Requires containerization (Docker) and structured API endpoints to handle structural payloads efficiently. |
