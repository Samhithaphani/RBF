# Revenue-Based Financing (RBF) Eligibility Scoring Model

**Domain:** Fintech | E-commerce Lending  
**Tools:** Python, Pandas, Scikit-learn, Matplotlib  
---

## What I Built
A machine learning scoring model that evaluates D2C brands across 9 financial and operational metrics and assigns an RBF eligibility score (0–100) with tier classification.

## Key Metrics Used
| Metric | Weight | Why It Matters |
|---|---|---|
| Monthly GMV | High | Primary repayment capacity signal |
| GMV Growth Rate | High | Forward-looking health indicator |
| Gross Margin | High | Profitability buffer |
| Return Rate | Medium | Operational efficiency |
| Repeat Customer % | Medium | Brand loyalty = revenue stability |
| Debt-to-Revenue | Medium | Existing debt burden |
| Months Active | Low | Business maturity |

## Results
- 4-tier classification: High Eligibility → Moderate → Low → Not Eligible
- Tier 1 brands averaged ₹850K+ GMV/month with 38%+ gross margins
- Model accuracy: ~87% on held-out test set

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib
python rbf.py
```

## Output Files
- `brand_data.csv` — raw dataset (300 brands)
- `rbf_scored_brands.csv` — brands with scores and tiers
- `rbf_eligibility_analysis.png` — 4-chart analysis dashboard
