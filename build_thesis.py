import collections, json, re, subprocess, sys
import numpy as np
from pypdf import PdfReader
from playwright.sync_api import sync_playwright

ATK = ["none", "nan", "sign_flip", "scale", "noise", "layer_scale", "label_flip", "backdoor"]
METH = ["fedavg", "median", "trimmed", "krum", "guard"]
MN = ["FedAvg", "Median", "Trimmed", "Krum", "FLGuard"]
SET = [(t, i) for t in ["image", "text", "audio"] for i in (True, False)]
lab = lambda t, i: f"{t}, {'IID' if i else 'non-IID'}"
M = json.load(open("results/main.json"))
G = collections.defaultdict(list)
for r in M: G[(r["task"], r["iid"], r["attack"], r["method"])].append(r)
mean = lambda L, k: float(np.nanmean([x[k] for x in L])) if not np.all(np.isnan([x[k] for x in L])) else float("nan")
f1 = lambda v, d=1: "n/a" if v != v else f"{100 * v:.{d}f}"
UA5 = ["sign_flip", "scale", "noise", "layer_scale", "label_flip"]


def table(cap, head, rows, cls="t"):
    h = "".join(f"<th{(' colspan=' + str(c)) if c > 1 else ''}>{t}</th>" for t, c in head[0])
    h2 = "<tr>" + "".join(f"<th>{t}</th>" for t in head[1]) + "</tr>" if len(head) > 1 else ""
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><caption>{cap}</caption><tr>{h}</tr>{h2}{body}</table>'


def bold(vals, best="max", fmt=None):
    ok = [v for v in vals if v == v]
    b = (max(ok) if best == "max" else min(ok)) if ok else None
    return [("<b>" + (fmt(v)) + "</b>" if v == b else fmt(v)) for v in vals]


def t_summary():
    rows = []
    for t, i in SET:
        clean = [mean(G[(t, i, "none", m)], "acc") for m in METH]
        atk = [np.mean([mean(G[(t, i, a, m)], "acc") for a in UA5]) for m in METH]
        rows.append([lab(t, i)] + bold(clean, fmt=f1) + bold(atk, fmt=f1))
    return table("Table 5. Test accuracy (%): without attack, and mean over five untargeted attacks (sign-flip, scale, noise, layer-scale, label-flip). Mean of 5 seeds; best per row and group in bold.",
                 [[("Setting", 1), ("No attack", 5), ("Mean under attack", 5)], [""] + MN + MN], rows)


def t_backdoor():
    rows = []
    for t, i in SET:
        asr = [mean(G[(t, i, "backdoor", m)], "asr") for m in METH]
        g = G[(t, i, "backdoor", "guard")]
        rows.append([lab(t, i)] + bold(asr, "min", f1) + [f1(mean(g, "tpr")), f1(mean(g, "fpr"))])
    return table("Table 6. Backdoor attack (6 of 20 clients): attack success rate (%, lower is better; best in bold) and FLGuard's detection (TPR) and false-alarm rate (FPR) in %.",
                 [[("Setting", 1), ("Attack success rate", 5), ("FLGuard", 2)], [""] + MN + ["TPR", "FPR"]], rows)


def t_ablation():
    Ab = json.load(open("results/ablation.json")); GA = collections.defaultdict(list)
    for r in Ab: GA[(r["task"], r["cfg"], r["attack"])].append(r)
    cfgs = sorted({r["cfg"] for r in Ab}); rows = []
    for c in cfgs:
        row = [c]
        for t in ["image", "text"]:
            row += [f1(mean(GA[(t, c, a)], "tpr"), 0) for a in ["sign_flip", "layer_scale", "label_flip", "backdoor"]]
            row += [f1(mean(GA[(t, c, "none")], "fpr"), 1)]
        rows.append(row)
    sub = ["sign-flip", "layer-scale", "label-flip", "backdoor", "FPR"]
    return table("Table 7. Cumulative ablation, non-IID data (3 seeds). Detection rate TPR (%) per attack and false-alarm rate FPR (%) on clean runs. NaN is always detected by Layer 1; scale and noise by the norm check (&ge;98.9%).",
                 [[("Configuration", 1), ("Image model", 5), ("Text model", 5)], [""] + sub + sub], rows)


def t_sketch():
    S = json.load(open("results/sketch_detect.json")); GS = collections.defaultdict(list)
    for r in S: GS[(r["k"], r["attack"])].append(r)
    E = {r["k"]: r for r in json.load(open("results/sketch_error.json"))["error"]}; rows = []
    for k in [0, 256, 64, 16]:
        e = E.get(k)
        ms = np.nanmean([x["guard_ms"] for a in ["none", "sign_flip"] for x in GS[(k, a)]])
        rows.append([("none" if k == 0 else str(k)), "1&times;" if k == 0 else f"{e['compression']:.1f}&times;",
                     "&ndash;" if k == 0 else f"{100 * e['norm_rel_err']:.2f}", "&ndash;" if k == 0 else f"{e['cos_abs_err']:.3f}"] +
                    [f1(mean(GS[(k, a)], "tpr"), 0) for a in ["sign_flip", "scale", "layer_scale", "label_flip", "backdoor"]] +
                    [f1(mean(GS[(k, "none")], "fpr"), 1), f"{ms:.1f}"])
    return table("Table 8. Count sketch on the text model, non-IID data (3 seeds): compression, mean norm error (%), mean cosine error, detection rates TPR (%), false-alarm rate on clean runs (%) and detector time per round (ms).",
                 [[("k", 1), ("compr.", 1), ("norm err %", 1), ("cos err", 1), ("TPR %", 5), ("FPR %", 1), ("ms", 1)], ["", "", "", ""] + ["sign-flip", "scale", "layer-scale", "label-flip", "backdoor", "", ""]], rows)


def t_noloss():
    N = json.load(open("results/noloss.json")); GN = collections.defaultdict(list)
    for r in N: GN[(r["task"], r["iid"], r["attack"])].append(r)
    ua6 = ["nan", "sign_flip", "scale", "noise", "layer_scale", "label_flip"]; rows = []
    for t, i in SET:
        ga = lambda src, k, al: np.mean([mean(src(t, i, a), k) for a in al])
        full = lambda t, i, a: G[(t, i, a, "guard")]; nol = lambda t, i, a: GN[(t, i, a)]
        rows.append([lab(t, i)] + [f1(ga(s, "acc", ua6)) for s in (full, nol)] + [f1(ga(s, "tpr", ATK[1:])) for s in (full, nol)] +
                    [f1(ga(s, "fpr", ["none"])) for s in (full, nol)] + [f1(ga(s, "tpr", ["backdoor"])) for s in (full, nol)])
    return table("Table 9. FLGuard with (&ldquo;val.&rdquo;) and without (&ldquo;data-free&rdquo;) the behavioural layer. Accuracy over the six NaN/untargeted attacks, mean TPR over all seven attacks, FPR on clean runs, and TPR for backdoors; all in %, 5 seeds.",
                 [[("Setting", 1), ("Accuracy", 2), ("Mean TPR", 2), ("Clean FPR", 2), ("Backdoor TPR", 2)], [""] + ["val.", "data-free"] * 4], rows)


def t_appendix():
    out = []
    for n, (t, i) in enumerate(SET, 1):
        rows = []
        for a in ATK:
            acc = [mean(G[(t, i, a, m)], "acc") for m in METH]
            g = G[(t, i, a, "guard")]
            rows.append([a.replace("_", "-")] + [("undef." if v != v else f1(v)) for v in acc] +
                        [("&ndash;" if a == "none" else f1(mean(g, "tpr"))), f1(mean(g, "fpr"))])
        asr = [mean(G[(t, i, "backdoor", m)], "asr") for m in METH]
        rows.append(["backdoor ASR"] + [f1(v) for v in asr] + ["", ""])
        out.append(table(f"Table A{n}. {t.capitalize()}, {"IID" if i else "non-IID"}: final accuracy (%) per method, FLGuard TPR and FPR (%).",
                         [[("Attack", 1), ("Accuracy (%)", 5), ("FLGuard", 2)], [""] + MN + ["TPR", "FPR"]], rows, "t small"))
    return "".join(out)


CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm; }
body { font-family: 'Liberation Serif','Times New Roman','DejaVu Serif',serif; font-size: 11pt; line-height: 1.42; color: #111; text-align: justify; hyphens: auto; }
h1 { font-size: 17pt; margin: 22pt 0 8pt; border-bottom: 1.2px solid #444; padding-bottom: 3pt; break-after: avoid; text-align: left; }
h2 { font-size: 12.5pt; margin: 13pt 0 4pt; break-after: avoid; text-align: left; }
h3 { font-size: 11pt; margin: 9pt 0 3pt; font-style: italic; break-after: avoid; text-align: left; }
h1.first, h1.pb { break-before: page; margin-top: 0; }
p { margin: 0 0 7pt; } ul, ol { margin: 2pt 0 7pt 18pt; padding: 0; } li { margin-bottom: 2.5pt; }
code { font-family: 'DejaVu Sans Mono','Liberation Mono',monospace; font-size: 9pt; }
pre { font-family: 'DejaVu Sans Mono',monospace; font-size: 8.5pt; background: #f4f4f4; padding: 7pt; border-radius: 3pt; line-height: 1.35; text-align: left; }
.title { text-align: center; padding-top: 38mm; break-after: page; }
.title .uni { font-size: 13pt; letter-spacing: .3pt; margin-bottom: 38pt; }
.title h1.tt { font-size: 24pt; border: none; text-align: center; line-height: 1.22; margin: 0 0 14pt; }
.title .sub { font-size: 12pt; font-style: italic; color: #333; margin-bottom: 50pt; text-align: center; }
.title .auth { font-size: 12pt; line-height: 1.55; text-align: center; }
.abs { break-after: page; } .abs p { margin-bottom: 8pt; } .kw { font-size: 10.5pt; }
h2.nonum { font-size: 16pt; border-bottom: 1.2px solid #444; padding-bottom: 3pt; margin: 0 0 12pt; }
.toc { break-after: page; } .toc div { display: flex; font-size: 9.8pt; line-height: 1.28; text-align: left; }
.toc .l1 { font-weight: bold; margin-top: 3.5pt; } .toc .l2 { padding-left: 16pt; }
.toc .dots { flex: 1; border-bottom: 1px dotted #888; margin: 0 4pt 4pt; } 
.eq { text-align: center; margin: 6pt 0 8pt; font-size: 11.5pt; position: relative; } .eq .en { position: absolute; right: 0; }
.fig { margin: 8pt 0 10pt; text-align: center; break-inside: avoid; } .fig img { width: 100%; max-width: 100%; }
.cap, caption { font-size: 9.5pt; color: #222; text-align: left; margin-top: 3pt; line-height: 1.3; }
caption { caption-side: top; padding-bottom: 4pt; font-weight: bold; }
table.t { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt; font-size: 9pt; break-inside: avoid; line-height: 1.25; }
table.t th, table.t td { border-top: 0.6px solid #999; border-bottom: 0.6px solid #999; padding: 2.5pt 4pt; text-align: center; }
table.t td:first-child, table.t th:first-child { text-align: left; } table.t th { background: #eef2f7; }
table.small { font-size: 8.5pt; } table.t:not(.small) td { }
.algo { border: 1px solid #888; background: #fafafa; padding: 7pt 10pt; margin: 8pt 0; font-size: 10pt; line-height: 1.45; break-inside: avoid; text-align: left; }
ol.refs { font-size: 9.5pt; line-height: 1.32; margin-left: 20pt; text-align: left; } ol.refs li { margin-bottom: 3pt; }
"""


def assemble():
    html = "".join(open(f"thesis/part{i}.html").read() for i in (1, 2, 3))
    for k, fn in dict(summary=t_summary, backdoor=t_backdoor, ablation=t_ablation, sketch=t_sketch, noloss=t_noloss, appendix=t_appendix).items():
        html = html.replace(f"<!--T:{k}-->", fn())
    html = html.replace('<h1 id="c1">', '<h1 id="c1" class="first">').replace('<h1 id="refs">', '<h1 id="refs">').replace('<h1 id="appA">', '<h1 id="appA" class="pb">')
    heads, n = [], [0]

    def addid(m):
        n[0] += 1
        heads.append((m.group(1), f"h{n[0]}", re.sub("<[^>]+>", "", m.group(2))))
        return f'<{m.group(1)} id="h{n[0]}">{m.group(2)}</{m.group(1)}>' if m.group(1) == "h2" else m.group(0)
    html = re.sub(r"<(h1|h2)(?: id=\"[^\"]*\")?(?: class=\"[^\"]*\")?>(.*?)</\1>", lambda m: m.group(0) if ('nonum' in m.group(0) or 'class="tt"' in m.group(0)) else (heads.append((m.group(1), re.sub("<[^>]+>", "", m.group(2)))) or m.group(0)), html)
    return html, [h for h in heads]


def toc_html(heads, pages):
    out = ""
    for lvl, text in heads:
        p = pages.get(text, "")
        out += f'<div class="{"l1" if lvl == "h1" else "l2"}"><span>{text}</span><span class="dots"></span><span>{p}</span></div>'
    return out


def render(html, path):
    full = f"<!doctype html><html><head><meta charset='utf-8'><title>FLGuard Thesis</title><style>{CSS}</style></head><body>{html}</body></html>"
    open("thesis/thesis.html", "w").write(full)
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page()
        pg.goto("file:///home/claude/flguard_project/thesis/thesis.html"); pg.wait_for_timeout(500)
        pg.pdf(path=path, format="A4", print_background=True, display_header_footer=True,
               header_template="<span></span>",
               footer_template="<div style='font-size:9px;width:100%;text-align:center;color:#555'><span class='pageNumber'></span></div>",
               margin=dict(top="22mm", bottom="22mm", left="20mm", right="20mm"))
        b.close()


def find_pages(path, heads):
    texts = [re.sub(r"\s+", " ", pg.extract_text() or "") for pg in PdfReader(path).pages]
    start = max(i for i, t in enumerate(texts) if "1. Introduction" in t)
    pages, cur = {}, start
    for lvl, text in heads:
        t = re.sub(r"\s+", " ", text)
        for i in range(cur, len(texts)):
            if t in texts[i]:
                pages[text] = i + 1; cur = i; break
    return pages, len(texts)


if __name__ == "__main__":
    html, heads = assemble()
    out = "thesis/FLGuard_Thesis.pdf"
    render(html.replace("<!--TOC-->", toc_html(heads, {})), out)
    pages, n = find_pages(out, heads)
    render(html.replace("<!--TOC-->", toc_html(heads, pages)), out)
    pages2, n2 = find_pages(out, heads)
    print("pages:", n2, "| toc stable:", pages == pages2, "| missing:", [h for _, h in heads if h not in pages2])
