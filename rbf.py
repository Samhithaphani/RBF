"""
Project 1: Revenue-Based Financing (RBF) Eligibility Scoring Model
===================================================================
Simulates D2C brand financial data and scores brands for RBF eligibility.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_brand_data(n=300):
    brands = []
    categories = ['Fashion', 'Beauty', 'Electronics', 'Food & Beverage', 'Home Decor', 'Sports']
    platforms = ['Shopify', 'Amazon', 'Flipkart', 'WooCommerce', 'Own Website']

    for i in range(n):
        monthly_gmv      = np.random.lognormal(mean=12, sigma=1.2)
        gmv_growth       = np.random.normal(0.08, 0.25)
        avg_order_value  = np.random.lognormal(mean=6.5, sigma=0.6)
        return_rate      = np.clip(np.random.beta(2, 10), 0.01, 0.45)
        repeat_customer  = np.clip(np.random.beta(3, 5), 0.1, 0.75)
        months_active    = np.random.randint(6, 60)
        gross_margin     = np.clip(np.random.normal(0.38, 0.12), 0.05, 0.75)
        debt_to_revenue  = np.clip(np.random.exponential(0.3), 0.0, 2.5)
        platform_count   = np.random.randint(1, 5)
        social_followers = np.random.lognormal(mean=9, sigma=1.5)

        
        score = 0
        if monthly_gmv > 500000:   score += 2
        elif monthly_gmv > 150000: score += 1
        if gmv_growth > 0.10:      score += 2
        elif gmv_growth > 0:       score += 1
        if gross_margin > 0.35:    score += 2
        elif gross_margin > 0.20:  score += 1
        if return_rate < 0.10:     score += 1
        if repeat_customer > 0.35: score += 1
        if months_active > 12:     score += 1
        if debt_to_revenue < 0.5:  score += 1

        eligible = 1 if score >= 6 else 0

        brands.append({
            'brand_id':         f'BRAND_{i+1:04d}',
            'category':         np.random.choice(categories),
            'platform':         np.random.choice(platforms),
            'monthly_gmv':      round(monthly_gmv, 2),
            'gmv_growth_rate':  round(gmv_growth, 4),
            'avg_order_value':  round(avg_order_value, 2),
            'return_rate':      round(return_rate, 4),
            'repeat_customer_pct': round(repeat_customer, 4),
            'months_active':    months_active,
            'gross_margin':     round(gross_margin, 4),
            'debt_to_revenue':  round(debt_to_revenue, 4),
            'platform_count':   platform_count,
            'social_followers': int(social_followers),
            'eligible_for_rbf': eligible
        })

    return pd.DataFrame(brands)

df = generate_brand_data(300)
df.to_csv('brand_data.csv', index=False)
print("✅ Dataset created: 300 D2C brands")
print(f"   Eligible for RBF: {df['eligible_for_rbf'].sum()} brands ({df['eligible_for_rbf'].mean()*100:.1f}%)\n")



features = [
    'monthly_gmv', 'gmv_growth_rate', 'avg_order_value',
    'return_rate', 'repeat_customer_pct', 'months_active',
    'gross_margin', 'debt_to_revenue', 'platform_count'
]

X = df[features]
y = df['eligible_for_rbf']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)
print("📊 Model Performance:")
print(classification_report(y_test, y_pred))


df['rbf_score']     = model.predict_proba(scaler.transform(X))[:, 1]
df['rbf_score_pct'] = (df['rbf_score'] * 100).round(1)

def assign_tier(score):
    if score >= 75:   return 'Tier 1 — High Eligibility'
    elif score >= 50: return 'Tier 2 — Moderate Eligibility'
    elif score >= 30: return 'Tier 3 — Low Eligibility'
    else:             return 'Tier 4 — Not Eligible'

df['rbf_tier'] = df['rbf_score_pct'].apply(assign_tier)



fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('RBF Eligibility Scoring Model — Velocity.in\nD2C Brand Analysis', 
             fontsize=15, fontweight='bold', y=0.98)

colors = {'Tier 1 — High Eligibility':     '#1D9E75',
          'Tier 2 — Moderate Eligibility': '#EF9F27',
          'Tier 3 — Low Eligibility':      '#E8593C',
          'Tier 4 — Not Eligible':         '#888780'}


ax1 = axes[0, 0]
tier_counts = df['rbf_tier'].value_counts()
bars = ax1.bar(range(len(tier_counts)), tier_counts.values,
               color=[colors[t] for t in tier_counts.index], width=0.6, edgecolor='white')
ax1.set_xticks(range(len(tier_counts)))
ax1.set_xticklabels([t.split('—')[0].strip() for t in tier_counts.index], fontsize=9)
ax1.set_title('Brand Distribution by RBF Tier', fontweight='bold')
ax1.set_ylabel('Number of Brands')
for bar, val in zip(bars, tier_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha='center', va='bottom', fontweight='bold')
ax1.spines[['top','right']].set_visible(False)


ax2 = axes[0, 1]
tier_color_map = df['rbf_tier'].map(colors)
sc = ax2.scatter(df['monthly_gmv']/1000, df['rbf_score_pct'],
                 c=tier_color_map, alpha=0.7, s=40, edgecolors='white', linewidth=0.5)
ax2.set_xlabel('Monthly GMV (₹ thousands)')
ax2.set_ylabel('RBF Score (%)')
ax2.set_title('GMV vs RBF Score', fontweight='bold')
ax2.axhline(y=75, color='#1D9E75', linestyle='--', alpha=0.5, label='Tier 1 threshold')
ax2.axhline(y=50, color='#EF9F27', linestyle='--', alpha=0.5, label='Tier 2 threshold')
patches = [mpatches.Patch(color=v, label=k.split('—')[0].strip()) for k,v in colors.items()]
ax2.legend(handles=patches, fontsize=8)
ax2.spines[['top','right']].set_visible(False)

ax3 = axes[1, 0]
importance = pd.Series(np.abs(model.coef_[0]), index=features).sort_values(ascending=True)
bars3 = ax3.barh(importance.index, importance.values, color='#1F4E79', alpha=0.8)
ax3.set_title('Feature Importance (Model Coefficients)', fontweight='bold')
ax3.set_xlabel('Absolute Coefficient Value')
ax3.spines[['top','right']].set_visible(False)

ax4 = axes[1, 1]
cat_elig = df.groupby('category')['eligible_for_rbf'].mean().sort_values(ascending=False)
bars4 = ax4.bar(range(len(cat_elig)), cat_elig.values * 100,
                color='#1D9E75', alpha=0.8, edgecolor='white')
ax4.set_xticks(range(len(cat_elig)))
ax4.set_xticklabels(cat_elig.index, rotation=25, ha='right', fontsize=9)
ax4.set_title('RBF Eligibility Rate by Category', fontweight='bold')
ax4.set_ylabel('Eligibility Rate (%)')
for bar, val in zip(bars4, cat_elig.values * 100):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
ax4.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('rbf_eligibility_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart saved: rbf_eligibility_analysis.png")


print("\n" + "="*55)
print("  BUSINESS INSIGHT SUMMARY")
print("="*55)
tier_summary = df.groupby('rbf_tier').agg(
    brands=('brand_id','count'),
    avg_gmv=('monthly_gmv','mean'),
    avg_score=('rbf_score_pct','mean')
).round(0)
print(tier_summary.to_string())
print("\n📌 Key Finding:")
t1 = df[df['rbf_tier']=='Tier 1 — High Eligibility']
print(f"   Tier 1 brands average ₹{t1['monthly_gmv'].mean()/1000:.0f}K GMV/month")
print(f"   with {t1['gross_margin'].mean()*100:.1f}% gross margins —")
print(f"   prime candidates for Velocity's RBF product.")
print("="*55)

df.to_csv('rbf_scored_brands.csv', index=False)
print("\n✅ Scored dataset saved: rbf_scored_brands.csv")
