import pandas as pd, numpy as np, subprocess
d = pd.read_csv("results/assignment.csv")
short = {"step timing":"Step timing","ccf":"CCF","gcc_phat":"GCC-PHAT","arx":"ARX","oe_sopdt_z":"SOPDT+Z","sparse_fir":"Lasso",
         "dcor":"dCor","mutual_info":"MI","transfer_entropy":"TE","tool consensus":"Tool"}
def table(df):
    return "\n".join(["| " + " | ".join([df.index.name or ""] + list(map(str, df.columns))) + " |",
        "|" + "---|"*(len(df.columns)+1)] + ["| " + " | ".join([str(i)] + list(map(str, r))) + " |" for i, *r in df.itertuples()])
def pivot(cases):
    p = d[d.case.isin(cases)].pivot_table(index="method", columns="case", values="err", aggfunc="median").reindex(index=list(short), columns=cases)
    p = p.map(lambda v: "n/s" if pd.isna(v) else "%.1f" % v); p.index = [short[i] for i in p.index]; p.index.name = "Method"; return table(p)
s = d[d.err.notna()]
rob = pd.DataFrame({"Runs": s.groupby("method").size(), "Within 2 min (%)": (100*s.assign(ok=s.err <= 2).groupby("method").ok.mean()).round(),
                    "Median runtime (s)": s.groupby("method").sec.median().round(3)}).reindex(list(short))
rob.index = [short[i] for i in rob.index]; rob.index.name = "Method"; rob["Runs"] = rob.Runs.astype(int)
v = pd.crosstab(d[d.method == "tool consensus"].case, d[d.method == "tool consensus"].verdict); v.index.name = "Case"
md = open("report_template.md").read()
for k, val in {"T1": pivot(["linear","short delay","large delay","nonlinear","step transients","single step"]),
               "T2": pivot(["high noise","missing samples","multiple inputs","changing flow","weak excitation","operating change"]),
               "T3": table(rob), "T4": table(v)}.items(): md = md.replace("{%s}" % k, val)
open("/tmp/report.md", "w").write(md)
subprocess.run(["pandoc", "/tmp/report.md", "-o", "reports/Delay_Time_Finder_final_report.docx"], check=True)

from docx import Document
p="reports/Delay_Time_Finder_final_report.docx"; doc=Document(p)
for tb in doc.tables:                       # keep each table on one page
    for i,row in enumerate(tb.rows):
        row._tr.get_or_add_trPr().insert(0, row._tr.makeelement("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}cantSplit", {}))
        for c in row.cells:
            for q in c.paragraphs: q.paragraph_format.keep_with_next = i < len(tb.rows)-1
doc.save(p)
from docx.text.paragraph import Paragraph
body=list(doc.element.body)
for i,el in enumerate(body):                # keep each table's lead-in line with it
    if el.tag.endswith("}tbl") and i and body[i-1].tag.endswith("}p"): Paragraph(body[i-1], doc._body).paragraph_format.keep_with_next=True
doc.save(p)
