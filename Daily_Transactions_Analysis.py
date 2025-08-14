import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

DATA_FILE = Path('Daily Household Transactions.csv')
FIG_DIR = Path('daily_txn_figures')
FIG_DIR.mkdir(exist_ok=True)

if not DATA_FILE.exists():
    raise FileNotFoundError(f'CSV not found: {DATA_FILE}. Place it next to this script.')

# Load
df = pd.read_csv(DATA_FILE)
df.columns = [c.strip().replace('\\n', ' ').replace('  ', ' ').strip() for c in df.columns]

def parse_date(x):
    for fmt in ('%d/%m/%Y %H:%M:%S', '%d/%m/%Y %H:%M', '%d/%m/%Y', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
        try:
            return datetime.strptime(str(x), fmt)
        except Exception:
            continue
    return pd.NaT

df['Date_parsed'] = df['Date'].apply(parse_date)
if df['Date_parsed'].isna().mean() > 0.5:
    df['Date_parsed'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

for col in ['Mode', 'Category', 'Subcategory', 'Note', 'Income/Expense', 'Currency']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

if 'Subcategory' in df.columns:
    df['Subcategory'] = df['Subcategory'].replace({'nan': np.nan}).fillna('Unknown')
if 'Note' in df.columns:
    df['Note'] = df['Note'].replace({'nan': np.nan}).fillna('Unknown')

df = df.dropna(subset=['Date_parsed', 'Amount', 'Income/Expense'])

df['Date'] = df['Date_parsed']
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.to_period('M').astype(str)
df['Day'] = df['Date'].dt.date

df['Income/Expense'] = df['Income/Expense'].str.title().replace({
    'Expense': 'Expense', 'Expenses': 'Expense', 'Expens': 'Expense', 'Income': 'Income'
})
df['IE_Sign'] = np.where(df['Income/Expense']=='Income', 1, -1)
df['Signed_Amount'] = df['IE_Sign'] * df['Amount']

# Save cleaned
CLEAN_FILE = Path('Daily Household Transactions - CLEANED.csv')
df.to_csv(CLEAN_FILE, index=False)

# Tables
by_mode = df.groupby('Mode')['Amount'].sum().sort_values(ascending=False).rename('Total Amount').reset_index()
by_category_total = df.groupby('Category')['Amount'].sum().sort_values(ascending=False).rename('Total Amount').reset_index()
by_subcategory_total = df.groupby('Subcategory')['Amount'].sum().sort_values(ascending=False).rename('Total Amount').reset_index()

# Plots
def save_plot(fig, filename):
    p = FIG_DIR / filename
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return p

fig = plt.figure(figsize=(8,5))
plt.hist(df['Amount'].dropna(), bins=50)
plt.title('Distribution of Transaction Amounts')
plt.xlabel('Amount'); plt.ylabel('Frequency')
save_plot(fig, '01_amount_distribution.png')

counts_ie = df['Income/Expense'].value_counts()
fig = plt.figure(figsize=(6,4))
plt.bar(counts_ie.index.astype(str), counts_ie.values)
plt.title('Transaction Counts by Type')
plt.xlabel('Type'); plt.ylabel('Count')
save_plot(fig, '02_counts_income_expense.png')

top_modes = by_mode.head(10)
fig = plt.figure(figsize=(10,5))
plt.bar(top_modes['Mode'].astype(str), top_modes['Total Amount'].values)
plt.title('Top Payment Modes by Total Amount')
plt.xlabel('Mode'); plt.ylabel('Total Amount')
plt.xticks(rotation=45, ha='right')
save_plot(fig, '03_top_modes_total_amount.png')

top_cats = by_category_total.head(10)
fig = plt.figure(figsize=(10,5))
plt.bar(top_cats['Category'].astype(str), top_cats['Total Amount'].values)
plt.title('Top Categories by Total Amount')
plt.xlabel('Category'); plt.ylabel('Total Amount')
plt.xticks(rotation=45, ha='right')
save_plot(fig, '04_top_categories_total_amount.png')

top_subcats = by_subcategory_total.head(10)
fig = plt.figure(figsize=(10,5))
plt.bar(top_subcats['Subcategory'].astype(str), top_subcats['Total Amount'].values)
plt.title('Top Subcategories by Total Amount')
plt.xlabel('Subcategory'); plt.ylabel('Total Amount')
plt.xticks(rotation=60, ha='right')
save_plot(fig, '05_top_subcategories_total_amount.png')

daily_signed = df.groupby('Day')['Signed_Amount'].sum().reset_index()
fig = plt.figure(figsize=(12,4))
plt.plot(pd.to_datetime(daily_signed['Day']), daily_signed['Signed_Amount'])
plt.title('Daily Net Amount (Income - Expense)')
plt.xlabel('Date'); plt.ylabel('Net Amount')
save_plot(fig, '06_daily_net_amount.png')

monthly = df.groupby(['Month', 'Income/Expense'])['Amount'].sum().reset_index()
monthly_pivot = monthly.pivot(index='Month', columns='Income/Expense', values='Amount').fillna(0)
fig = plt.figure(figsize=(12,4))
x = pd.PeriodIndex(monthly_pivot.index, freq='M').to_timestamp()
plt.plot(x, monthly_pivot.get('Income', pd.Series(dtype=float)).values, label='Income')
plt.plot(x, monthly_pivot.get('Expense', pd.Series(dtype=float)).values, label='Expense')
plt.title('Monthly Totals: Income vs Expense')
plt.xlabel('Month'); plt.ylabel('Total Amount')
plt.legend()
save_plot(fig, '07_monthly_income_vs_expense.png')

daily_signed_sorted = daily_signed.sort_values('Day')
daily_signed_sorted['Cumulative_Net'] = daily_signed_sorted['Signed_Amount'].cumsum()
fig = plt.figure(figsize=(12,4))
plt.plot(pd.to_datetime(daily_signed_sorted['Day']), daily_signed_sorted['Cumulative_Net'])
plt.title('Cumulative Net Amount Over Time')
plt.xlabel('Date'); plt.ylabel('Cumulative Net')
save_plot(fig, '08_cumulative_net.png')

# Export quick summary
summary_for_export = pd.DataFrame({
    'Metric': ['Total Records', 'Total Expense', 'Total Income', 'Net (Income - Expense)',
               'Date Range Start', 'Date Range End'],
    'Value': [len(df),
              round(df.loc[df['Income/Expense']=='Expense', 'Amount'].sum(), 2),
              round(df.loc[df['Income/Expense']=='Income', 'Amount'].sum(), 2),
              round(df['Signed_Amount'].sum(), 2),
              str(df['Date'].min()), str(df['Date'].max())]
})
summary_for_export.to_csv('Daily Household Transactions - SUMMARY.csv', index=False)

print('Done. Outputs written to:', CLEAN_FILE, 'and', FIG_DIR)
