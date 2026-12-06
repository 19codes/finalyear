import pandas as pd

df = pd.read_csv("scratch/series_activity_stats.csv")
with open("scratch/table_markdown.txt", "w", encoding="utf-8") as f:
    f.write("| # | Combination | Total Records | Active Days | Series Date Span | Longest Gap (Days) | In-Span Inactive % | Global Inactive % (2,194 d) |\n")
    f.write("|---|---|---:|---:|:---:|---:|---:|---:|\n")
    for idx, r in df.iterrows():
        f.write(
            f"| {idx+1} | `{r['Category']}` × `{r['Warehouse']}` | {int(r['Total_Records']):,} | {int(r['Active_Days']):,} | {r['Series_Min_Date']} to {r['Series_Max_Date']} | {int(r['Longest_Gap_Days'])} | {r['Share_No_Record_Series']*100:.1f}% | {r['Share_No_Record_Global']*100:.1f}% |\n"
        )
print(f"Written {len(df)} rows to scratch/table_markdown.txt")

