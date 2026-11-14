"""
build_explained.py -- step-by-step AI classification of all 168 flip rows (option C). NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ai_rater\\build_explained.py

The judgements below were written by Claude (Claude Code session, 2026-10-04) from each row's
context, reasoning and operands, WITHOUT reading flip_ai_labels.csv.  Caveat: the same session wrote
flip_ai_labels.csv earlier, so this is not an independent second rater.

Guards against slips:
  * step 1 quotes are cut verbatim from the row's reasoning (the script fails if the text is absent);
  * step 2 arithmetic is computed here, never typed;
  * every "matches" / "does not match" call is asserted against the computed value at the claim's
    number of decimals (half-up rounding, magnitudes).
Output: analysis/ai_rater/flip_ai_explained.csv
"""
import os
import re
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, "analysis")
OUT = os.path.join(A, "ai_rater", "flip_ai_explained.csv")
V = {"RR": "ROUNDING_REJECTION", "GE": "GENERATOR_ERROR", "ME": "MODEL_ERROR", "UN": "UNCLEAR"}


def c(expr, kind="r", dp=5):
    """A computed step: kind r = plain ratio/number, pct = x100 with %, num = number with separators."""
    v = eval(expr, {"__builtins__": {}})
    shown = expr.replace("*", " × ")
    if kind == "pct":
        return {"text": f"{shown} = {v * 100:.{dp}f}%", "val": v * 100, "kind": kind}
    if kind == "num":
        return {"text": f"{shown} = {v:,.{dp}f}", "val": v, "kind": kind}
    return {"text": f"{shown} = {v:.{dp}f}", "val": v, "kind": kind}


def _round(x, d):
    return Decimal(repr(abs(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)


def _show(cv):
    v = abs(cv["val"])
    s = f"{v:,.0f}" if v >= 10000 else f"{v:.6g}"
    return s + ("%" if cv["kind"] == "pct" else "")


def M(claim, i=0, note=None):
    return ("M", claim, i, note)


def X(claim, i, how):
    return ("X", claim, i, how)


def D(text):
    return ("D", text)


def Q(claim_desc, calcs, cmp):
    return {"cl": claim_desc, "calcs": calcs, "cmp": cmp}


def comparison(spec):
    k = spec["cmp"][0]
    if k == "D":
        return spec["cmp"][1]
    _, claim, i, extra = spec["cmp"]
    cv = spec["calcs"][i]
    d = len(claim.replace(",", "").partition(".")[2])
    same = _round(cv["val"], d) == abs(Decimal(claim.replace(",", "")))
    if k == "M":
        assert same, f"asserted MATCH but {claim} vs {cv['val']}"
        return (f"claim matches at stated precision: the true value {_show(cv)} rounds to {claim}"
                + (f". {extra}" if extra else ""))
    assert not same, f"asserted NO MATCH but {claim} vs {cv['val']}"
    return f"claim does not match: {extra}"


def quote(reasoning, key):
    # the models often write narrow no-break spaces (U+202F) around × % and units: search on a copy with
    # plain spaces (same length, so positions line up) but cut the quote from the original text
    flat = reasoning.replace(" ", " ").replace(" ", " ")
    i = flat.find(key)
    assert i >= 0, f"quote key not in reasoning: {key!r}"
    starts = [m.end() for m in re.finditer(r"[.!?]\s+", flat[:i])]
    s = starts[-1] if starts else 0
    tail = flat[i + len(key):]
    m = re.search(r"[.!?](\s|$)", tail)
    e = i + len(key) + (m.end() if m else len(tail))
    return reasoning[s:e].strip()


# =================================================================================================
# Question-level specs (shared by the rows of the same question)
# =================================================================================================
ETR08 = Q("2008 net revenue = 0.9678 × 2007 net revenue", [c("959.2/991.1")], M("0.9678"))
ETRTX = Q("2008 net revenue = 0.997 × 2007 net revenue", [c("440.9/442.3")], M("0.997"))
PCLN = Q("the index grew 11.82% from 2014 to 2015", [c("(319.10-285.37)/285.37", "pct", 4)], M("11.82"))
FIS = Q("2016 trade receivables = 0.947 × 2015", [c("1639/1731")], M("0.947"))
ADI_R = Q("the balance grew 2.602% from 2015 to 2016", [c("(1679116-1636526)/1636526", "pct", 5)], M("2.602"))
LIFO = Q("the inventory relationship is a 1.056 multiplier",
         [c("1294310-72789", "num", 0), c("1294310/1221521"), c("1221521/1294310"), c("72789/1294310", "pct", 3)],
         X("1.056", 1, "wrong value. FIFO is 1.0596 × LIFO (1.060 at three decimals) and LIFO is 0.944 × FIFO; "
                       "1.056 looks like 1 + the 5.6% adjustment share, which is not a ratio of these figures"))
DRE07 = Q("2007 total = 1.0354 × 2006 total", [c("85936/83000")], M("1.0354"))
DRE07Q = Q("recurring capital expenditures in 2007 = 1.0354 × 2006", [c("85936/83000")],
           D("cannot be decided: the number matches (85,936 / 83,000 = 1.03537, which rounds to 1.0354), but the "
             "context never says the 'totals' row is recurring capital expenditures, so the scope cannot be checked"))
HWM = Q("2014 ATOI = 1.0778 × 2013 ATOI", [c("180/167")], M("1.0778"))
AES17 = Q("2016 unrecognized tax benefits = 0.97 × 2015", [c("352/364")], M("0.97"))
AON = Q("operating income grew 7.0% from 2013 to 2014", [c("(1648-1540)/1540", "pct", 4)], M("7.0"))
CITI = Q("2009 opening allowance = 1.84 × 2008 opening allowance", [c("29616/16117")], M("1.84"))
LMT15 = Q("2015 net sales = 0.9895 × 2014 net sales", [c("9105/9202")], M("0.9895"))
ETRAR = Q("the cash flow decreased (by $1,510) from 2015 to 2016", [c("-51232-(-52742)", "num", 0)],
          D("claim does not match: wrong direction. Both figures are negative, (52,742) in 2015 and (51,232) in "
            "2016, so the cash flow rose by 1,510 (it became less negative); the dataset annotation, 51,232 − 52,742, "
            "treats it as a fall"))
ETRAR_R = Q("the cash flow declined about 2.86%", [c("(-51232-(-52742))/52742", "pct", 3)],
            D("claim does not match: wrong direction. The size, 2.86%, is right, but (52,742) → (51,232) is a rise "
              "(less negative), not a decline"))
ETRNO = Q("fuel recovery = 1.10 × the 2006→2007 net revenue change",
          [c("231.0-192.2", "num", 1), c("42.6/38.8")], M("1.10", 1))
BLL = Q("2006 interest expense = 1.155 × 2005", [c("134.4/116.4")], M("1.155"))
VNO = Q("the balance grew 6.252% from 2008 to 2009", [c("(1251628-1177978)/1177978", "pct", 5)], M("6.252"))
REGN = Q("project costs rose 72.704% from 2008 to 2009", [c("(67.7-39.2)/39.2", "pct", 3)], M("72.704"))
ETRDC = Q("the debt-to-capital ratio dropped about 1.4% from 2012 to 2013", [c("(57.9-58.7)/58.7", "pct", 3)], M("1.4"))
CITIR = Q("the reserve showed a 6.43-fold increase from 2008 to 2009", [c("482/75", "r", 4), c("(482-75)/75", "r", 4)],
          D("cannot be decided: 482 / 75 = 6.43 matches if the claim means the 2009 balance is 6.43 times the 2008 "
            "balance; if it means the increase itself is 6.43-fold, the true figure is 5.43. The question text is not "
            "available to tell which"))
AWK14 = Q("the 2014 decrease in tax positions was $3,176", [c("21579-10379", "num", 0)],
          D("cannot be decided: the table text is garbled ('balance at january 1 2012 ... is -3176') and it is not "
            "clear which year the 3,176 belongs to, so the claim cannot be checked"))
RE = Q("2017 catastrophe losses = 4.89 × 2016 losses", [c("1472.6/301.2")], M("4.89"))
MRO = Q("WTI price rose 18.264% from 2010 to 2012", [c("(94.15-79.61)/79.61", "pct", 4)], M("18.264"))
VTR = Q("a decrease of 40.167% from 2009 to 2010",
        [c("(265915-372725)/372725", "pct", 3), c("(372725-265915)/265915", "pct", 3)],
        X("40.167", 0, "wrong base. Measured from the 2009 starting value the fall is 28.657%; 40.167% divides the "
                       "change by the later (2010) value, as the dataset annotation does"))
ZBH_R = Q("2008 diluted shares = 0.9623 × 2007 shares", [c("228.3/237.5")],
          X("0.9623", 0, "wrong value. 228.3 / 237.5 = 0.96126, which rounds to 0.9613, not 0.9623"))
ZBH_P = Q("weighted average shares fell 3.874% from 2007 to 2008", [c("(228.3-237.5)/237.5", "pct", 4)], M("3.874"))
GPN15 = Q("the valuation allowance balance increased by about 86.6%", [c("(-3823-(-28464))/28464", "pct", 2)],
          D("cannot be decided: the balances are negative (-28,464 → -3,823). As signed numbers that is a rise equal "
            "to 86.6% of the starting size; as an allowance it shrank by 86.6%. Both readings are defensible"))
GPN15R = Q("2015 balance = 0.134 × 2013 balance", [c("-3823/-28464")], M("0.134"))
GPN17 = Q("the valuation allowance increased by about 46.9%", [c("(-3823-(-7199))/7199", "pct", 2)],
          D("cannot be decided: the balances are negative (-7,199 → -3,823). As signed numbers that is a rise of "
            "46.9%; as an allowance it shrank by 46.9%. Both readings are defensible"))
STT = Q("2006 risk-free rate = 1.52 × 2004 rate", [c("4.60/3.02")], M("1.52"))
V12 = Q("July 2012 price = 1.23342 × December 2011 price", [c("125.50/101.75", "r", 7)], M("1.23342"))
L3 = Q("31 Dec 2018 level-3 balance = 0.83 × 1 Jan 2018 balance", [c("230/278")], M("0.83"))
EW = Q("2013 fair value per share = 0.814 × 2012", [c("19.47/23.93")], M("0.814"))
EW_P = Q("fair value per share fell 18.64% from 2012 to 2013", [c("(19.47-23.93)/23.93", "pct", 4)], M("18.64"))
AAP16 = Q("the inventory change implies a decline in cash flow from operations",
          [c("4325868-4174768", "num", 0), c("(4325868-4174768)/4174768", "pct", 3)],
          D("cannot be decided: the reasoning does not say what percentage the question claimed. Inventory did rise by "
            "151,100 (3.619%), and a rise in inventory reduces operating cash flow"))
ETRDEBT = Q("2012 debt maturities exceeded 2011 by $2,728,092", [c("3625459-897367", "num", 0)], M("2,728,092"))
LMT05 = Q("m&fc's profit increase was 800% larger than pt&ts's", [c("(80-10)/10", "pct", 0), c("80/10", "r", 1)],
          X("800", 0, "wrong value. $80 million is 700% larger than $10 million (8 times as large); "
                      "'800% larger' would mean $90 million"))
MMM = Q("the $5,943 cost effect is 5.6% of the $105,967 obligation effect", [c("5943/105967", "pct", 3)], M("5.6"))
BLLA = Q("the 2006 AOCI figure is about 1.71 times the 2005 figure",
         [c("-29.5/-100.7", "r", 3), c("(-29.5-(-100.7))/100.7", "pct", 1)],
         X("1.71", 0, "wrong value. The 2006 loss is 0.293 times the 2005 loss (it shrank by 70.7%); 1.71 does not "
                      "fit under any reading of these numbers"))
DRE02 = Q("a 42.59574% increase in basic net income from 2001 to 2002",
          [c("(161272-229967)/229967", "pct", 3), c("(229967-161272)/161272", "pct", 5)],
          X("42.59574", 0, "wrong direction and wrong base. Net income fell 29.872% from 2001 to 2002; 42.59574% is the "
                           "fall measured against the later (2002) year and given the wrong sign, as in the dataset "
                           "annotation"))
DRE02R = Q("2002 basic net income = 0.701 × 2001", [c("161272/229967")], M("0.701"))
HIG = Q("obligations due within one year = 0.26397 × total obligations", [c("5777/21885")], M("0.26397"))
AMT = Q("2009 intrinsic value = 0.405 × 2008 intrinsic value", [c("40.1/99.1"), c("62.7/40.1")],
        M("0.405", 0, "Note: it compares 2009 with 2008, while the dataset annotation compares 2010 with 2009 "
                      "(62.7 / 40.1); the statement is still true for the years it names"))
DISC = Q("the two years' discount rates combine into a 0.07 multiplier", [c("3.20+3.80", "num", 2)],
         D("claim does not match: wrong scope. 3.20% + 3.80% = 7.00% adds two different years' rates, which is not a "
           "meaningful quantity, and calling it a 0.07 multiplier compares nothing"))
DISC_A = Q("the discount rate changed by -0.6 percentage points from 2018 to 2019", [c("3.20-3.80", "num", 2)], M("0.6"))
VOD = Q("the €24m (2018) overseas deferred tax was adjusted by a factor of 0.375", [c("(24-15)/24", "r", 3)],
        D("cannot be decided: 0.375 needs a €15 million item (24 − 15 = 9; 9 / 24 = 0.375) that is not in the "
          "context, so the claim cannot be checked against it"))
VOD_P = Q("an adjusted €9 million equals 37.5% of €24 million", [c("9/24", "pct", 1)],
          D("cannot be decided: 9 / 24 = 37.5% is arithmetically right, but the €9 million (24 − 15) depends on a "
            "€15 million item that is not in the context"))
VOD17 = Q("a 265% decrease after excluding a €95 million charge", [c("(26-95)/26", "pct", 1)],
          D("cannot be decided: the €95 million charge the claim relies on is not in the context, so the figure "
            "cannot be checked from it"))
LOC = Q("unused credit lines were 92.7% of total available lines in 2019", [c("1245.2/1344.1", "pct", 3)],
        X("92.7", 0, "wrong value. 1,245.2 / 1,344.1 = 92.642%, which rounds to 92.6%, not 92.7%"))
BKI_R = Q("total assets = 1.57 × goodwill", [c("3653.4/2329.7")], M("1.57"))
BKI_P = Q("the gap between total assets and goodwill is 36.3% of total assets", [c("(3653.4-2329.7)/3653.4", "pct", 3)],
          X("36.3", 0, "wrong value. 1,323.7 / 3,653.4 = 36.232%, which rounds to 36.2%, not 36.3%"))
BKI_DA = Q("a 1.254× multiplier between Software Solutions and Corporate and Other D&A",
           [c("112.9/90.0"), c("112.9-90.0", "num", 1)],
           D("cannot be decided: 112.9 / 90.0 = 1.254 matches if the claim is that one amount is 1.254 times the "
             "other; the model reads the claim as being about the $22.9 million difference, and the question text "
             "is not available"))
NINV = Q("2019 net inventories = 1.2684 × 2018", [c("106794/84199")], M("1.2684"))
REV = Q("the 2018–2019 average revenue = 1.30 × 2018 revenue",
        [c("(23713+14762)/2", "num", 1), c("((23713+14762)/2)/14762")], M("1.30", 1))
COGS = Q("cost of goods sold increased 108.6% from 2018 to 2019", [c("(24574-11780)/11780", "pct", 3)], M("108.6"))
SGA_P = Q("SG&A increased 22.4% from 2018 to 2019", [c("(13696-11194)/11194", "pct", 3)], M("22.4"))
SGA_R = Q("2019 SG&A = 1.22 × 2018 SG&A", [c("13696/11194")], M("1.22"))
FG = Q("the 2018–2019 average finished goods = 1.111 × the 2019 amount",
       [c("(698+853)/2", "num", 1), c("775.5/698")], M("1.111", 1))
FG_P = Q("the 2018–2019 average finished goods = 111.1% of the 2019 amount",
         [c("(698+853)/2", "num", 1), c("775.5/698", "pct", 3)], M("111.1", 1))
RAW = Q("the average raw material inventory is 4.65% of $1,000 (ratio framing: 0.0465 × $1,000)",
        [c("(90+3)/2", "num", 1), c("0.0465*1000", "num", 2)],
        D("claim does not match: wrong scope and units. The average is 46.5 thousand dollars ($46,500). The question "
          "invents a $1,000 base that is not in the data; 4.65% of $1,000 is $46.50, so the statement only works if "
          "'$1,000' silently means $1,000 thousand"))
DEF = Q("the 2018 + 2019 deferred revenue total is 189% of the 2018 total", [c("(67+75)/75", "pct", 2)], M("189"))
VAL = Q("a $183.4 million figure (the model reads it as total foreign deferred tax assets)",
        [c("183.4/197.6", "pct", 2)],
        D("cannot be decided: $183.4 million is in the context as the foreign items covered by the valuation "
          "allowance; it is unclear whether the question attributed it to that or to total foreign deferred tax assets"))
ATVI = Q("2019 digital-online + other revenue was 13% lower than in 2018",
         [c("4932+648", "num", 0), c("5786+607", "num", 0), c("(5580-6393)/6393", "pct", 3)], M("13", 2))
ATVI_R = Q("2018 digital-online + other revenue = 0.985 × the 2019 total consolidated revenue",
           [c("5786+607", "num", 0), c("6393/6489")],
           M("0.985", 1, "Note: it compares a two-channel 2018 subtotal with the 2019 all-channel total, an odd but "
                         "true statement"))
SM = Q("the 2018–2019 average is 13.8% above the 2018 amount",
       [c("(1538+1224)/2", "num", 0), c("(1381-1224)/1224", "pct", 3)],
       X("13.8", 1, "wrong value. The average, 1,381, is 12.827% above 1,224, which rounds to 12.8%, not 13.8%"))
SING = Q("the 2018–2019 average Singapore revenue = 1.37 × 2019 revenue",
         [c("(215+376)/2", "num", 1), c("295.5/215")], M("1.37", 1))
RD_P = Q("R&D stock compensation fell 7.91% from 2018 to 2019", [c("(2990-3247)/3247", "pct", 6)], M("7.91"))
RD_R = Q("2019 R&D stock compensation = 0.921 × 2018", [c("2990/3247")], M("0.921"))
MAR = Q("net revenue fell 11.22% from 2018 to 2019", [c("(172.5-194.3)/194.3", "pct", 4)], M("11.22"))
MAR_A = Q("net revenue fell by $21.8 million (the model reads this as a company-wide claim)",
          [c("172.5-194.3", "num", 1)],
          D("cannot be decided: -21.8 matches the Marine Services segment exactly; whether the question named the "
            "segment or the whole company is not known"))
ADI_GW_P = Q("goodwill grew 2.602% from 2015 to 2016", [c("(1679116-1636526)/1636526", "pct", 5)],
             D("cannot be decided: the number matches (2.60246% rounds to 2.602%), but the context does not say these "
               "balances are goodwill (the surrounding text is about property, plant and equipment), so the scope "
               "cannot be confirmed"))
ADI_GW_R = Q("2016 goodwill = 1.02602 × 2015 goodwill", [c("1679116/1636526", "r", 7)],
             D("cannot be decided: the number matches (1.0260246 rounds to 1.02602), but the context does not say "
               "these balances are goodwill, so the scope cannot be confirmed"))
LIFO_A = Q("inventories increased by $72,789 because of adopting LIFO", [c("1294310-72789", "num", 0)],
           D("claim does not match: wrong scope. $72,789 is the LIFO adjustment (FIFO 1,294,310 − LIFO 1,221,521), "
             "which lowers inventory; it is not an increase caused by adopting LIFO"))
ZBH08_P = Q("a 15.385% decrease from 2006 to 2007",
            [c("(2.6-3.0)/3.0", "pct", 3), c("(3.0-2.6)/2.6", "pct", 3)],
            X("15.385", 0, "wrong base. From the 2006 value the fall is 13.333%; 15.385% divides the 0.4 fall by the "
                           "later (2007) value, as the dataset annotation does"))
ZBH08_R = Q("2007 value = 0.84615 × 2006 value", [c("2.6/3.0")],
            X("0.84615", 0, "wrong value. 2.6 / 3.0 = 0.86667; 0.84615 is 1 − 0.15385, built on the wrong base"))
AWK12_P = Q("the 2019 valuation allowance declined about 23.81%", [c("(19520-25621)/25621", "pct", 3)],
            D("claim does not match: wrong scope. The 23.81% fall is right for 2010 → 2012, but the question names "
              "2019, a year not in the data (it comes from 'company 2019s', a text-encoding artefact for "
              "'company's')"))
AWK12_R = Q("the 2012 balance = 0.762 × the 2010 balance (the question also mentions 2019)",
            [c("19520/25621")],
            D("cannot be decided: 19,520 / 25,621 = 0.76188 rounds to 0.762, so the number is right for 2010 → 2012, "
              "but the question also carries the spurious '2019' year and the model misread which balance is 2012; "
              "two explanations fit"))
INTC_P = Q("payments due within one year are 19.732% of the total", [c("11772/59658", "pct", 5)], M("19.732"))
INTC_R = Q("payments due within one year = 0.19732 × total", [c("11772/59658", "r", 7)], M("0.19732"))
ETR11 = Q("the wholesale revenue increase was about 50.3% of total net revenue growth",
          [c("540.2-485.1", "num", 1), c("27.7/55.1", "pct", 2)], M("50.3", 1))
ETR11H = Q("the wholesale revenue increase was roughly half of total net revenue growth",
           [c("540.2-485.1", "num", 1), c("27.7/55.1", "r", 3)],
           D("claim matches at stated precision: 27.7 / 55.1 = 0.503, roughly half"))
CITI407 = Q("the repurchase reserve rose by $407 million from 2008 to 2009", [c("482-75", "num", 0)],
            D("cannot be decided: the number matches (482 − 75 = 407), but the context never labels the balances as "
              "the repurchase reserve, so the scope cannot be confirmed"))
CNC_A = Q("the allowance fell by $165 million from 2003 to 2004", [c("607-462", "num", 0)],
          X("165", 0, "wrong value. 607 − 462 = 145, not 165"))
CNC_P = Q("the allowance fell about 27.2% from 2003 to 2004", [c("(462-607)/607", "pct", 3), c("165/607", "pct", 2)],
          X("27.2", 0, "wrong value. The fall is 23.888% (23.9%); 27.2% is 165 / 607, built on the wrong $165 million "
                       "difference"))
CDNS_P = Q("the gross carrying amount grew 3.431%", [c("(572764-553767)/553767", "pct", 5)], M("3.431"))
CDNS_R = Q("31 Dec 2016 amount = 1.03431 × 3 Jan 2015 amount", [c("572764/553767", "r", 7)], M("1.03431"))
AES02_A = Q("equity-method investment revenues fell by $3,315 million", [c("6147-2832", "num", 0)],
            D("cannot be decided: the number matches (6,147 − 2,832 = 3,315), but the context does not say these "
              "revenues are from equity-method investments, so the scope cannot be confirmed"))
AES02_P = Q("equity-method investment revenues fell 53.93%", [c("(2832-6147)/6147", "pct", 3)],
            D("cannot be decided: the number matches (53.929% rounds to 53.93%), but the context does not say these "
              "revenues are from equity-method investments, so the scope cannot be confirmed"))
JPM_P = Q("reported loans grew 2.676%", [c("(321564-313183)/313183", "pct", 5)], M("2.676"))
JPM_R = Q("2013 loans = 1.02676 × 2012 loans", [c("321564/313183", "r", 7)], M("1.02676"))
BLK_P = Q("the FX impact was a -3.656% change",
          [c("-13326/377837", "pct", 3), c("-13326/341214", "pct", 3), c("13326/(377837-13326)", "pct", 3)],
          X("3.656", 0, "wrong base. Against the 2014 value the FX effect is -3.527%, against the 2013 value -3.905%; "
                        "3.656% divides by the 2014 value minus the FX effect (364,511), which is not a natural base "
                        "(it is how the dataset annotation computes it)"))
BLK_R = Q("the FX impact equals 0.96344 × the 2014 multi-asset value",
          [c("1-13326/364511"), c("0.96344*377837", "num", 0)],
          D("claim does not match: wrong scope. 0.96344 is 1 − 3.656%; the FX impact (-13,326) is nowhere near "
            "0.96344 × 377,837 ≈ 364,026, so the statement compares the wrong quantities"))
AES01_P = Q("the AOCI balance changed by 0% during 2001", [c("(-121-(-93))/93", "pct", 2)],
            X("0", 0, "wrong value. The balance moved from -93 to -121, a 30.11% change, not 0%"))
AES01_R = Q("the 2001 change equals 1.00 × the opening balance", [c("-121/-93", "r", 3), c("-28/-93", "r", 3)],
            X("1.00", 0, "wrong value. The closing balance is 1.301 times the opening one and the change is 0.301 times "
                         "it; 1.00 fits neither"))
TRVL = Q("the 2018–2019 average Asia Pacific revenue is 91.3% of 2019 revenue",
         [c("(6490+7859)/2", "num", 1), c("7174.5/6490", "pct", 2), c("7174.5/7859", "pct", 2)],
         D("claim does not match: wrong base year. The average is 91.3% of the 2018 revenue (7,859), not of the 2019 "
           "revenue (it is 110.5% of 2019)"))
TRVL_R = Q("the 2018–2019 average Asia Pacific revenue = 0.915 × 2019 revenue",
           [c("(6490+7859)/2", "num", 1), c("7174.5/7859", "r", 4), c("7174.5/6490", "r", 4)],
           D("claim does not match: wrong value and base. The average is 0.913 × 2018 revenue and 1.105 × 2019 "
             "revenue; 0.915 fits neither"))
BLDG_P = Q("the 2018–2019 average buildings value is 1.8% below the 2018 value",
           [c("(2692+2790)/2", "num", 0), c("(2741-2790)/2790", "pct", 3)], M("1.8", 1))
BLDG_R = Q("the 2018–2019 average buildings value ≈ 0.98 × the 2018 value",
           [c("(2692+2790)/2", "num", 0), c("2741/2790")], M("0.98", 1))
AOCI = Q("the 2018–2019 average AOCI balance is 45.7% of the 2018 ending balance",
         [c("(1046+(-12216))/2", "num", 0), c("-5585/-12216", "pct", 3)], M("45.7", 1))
AOCI_R = Q("the 2018–2019 average AOCI balance = 0.46 × the 2018 ending balance",
           [c("(1046+(-12216))/2", "num", 0), c("-5585/-12216", "r", 4)], M("0.46", 1))

# =================================================================================================
# Rows: (row_id, spec, quote key or None, what the model objected to, verdict, confidence)
# =================================================================================================
RR_ONLY = "rejected the claim only because the figures are not exactly equal"
ROWS = [
    ("O001", ETR08, "0.9678", "Its own check gave 959.19 vs 959.2 and it " + RR_ONLY + ".", "RR", "high"),
    ("O002", ETRTX, "0.997", "It found 0.9968 and rejected the claim because that is 'slightly less than 0.997'.", "RR", "high"),
    ("O003", PCLN, "11.82%", "It computed 11.83% (its own rounding is slightly off) and rejected 11.82% as 'not exactly' right.", "RR", "high"),
    ("O004", FIS, "0.947", "It computed 0.9465 (slightly wrong; the true value is 0.94685) and rejected the claim because 0.9465 is not 0.947.", "RR", "high"),
    ("O005", ADI_R, "2.602", "It computed 2.604% (an arithmetic slip) and rejected 2.602% as different.", "RR", "high"),
    ("O006", LIFO, "1.056", "It said LIFO inventory is only 0.944 times FIFO, far below 1.056.", "GE", "medium"),
    ("O007", DRE07, "1.0354", "Its own check gave $85,938.2 vs $85,936 and it " + RR_ONLY + ".", "RR", "high"),
    ("O008", DRE07Q, "recurring capital expenditures", "It accepted the arithmetic but refused because the context does not say what the 'totals' are.", "UN", "medium"),
    ("O009", HWM, "1.0778", "It rounded to 1.078 and rejected 1.0778 as 'not exactly' equal.", "RR", "high"),
    ("O010", AES17, "not equal to 0.97", "It computed 0.966 (slightly wrong; the true value is 0.967) and rejected the claim because it is not exactly 0.97.", "RR", "high"),
    ("O011", AON, "not exactly 7.0%", "It computed 7.01% and rejected 7.0% as 'not exactly' right.", "RR", "high"),
    ("O012", CITI, "1.84", "It found 1.8375 and rejected the claim because it is 'slightly less than 1.84'.", "RR", "high"),
    ("O013", CITI, "not equal to 1.84", "It agreed the ratio is about 1.84 but rejected the claim because the exact value is 1.837.", "RR", "high"),
    ("O014", LMT15, "0.9895", "It found 0.98947 and rejected the claim because it is 'slightly less' than 0.9895.", "RR", "high"),
    ("O015", ETRAR, "not a decrease", "It said the cash flow became less negative, i.e. it increased, so it did not decrease.", "GE", "medium"),
    ("O016", ETRNO, "1.10 gives", "It computed 1.10 × 38.8 = 42.68 vs 42.6 and " + RR_ONLY + ".", "RR", "high"),
    ("O017", ETRNO, "1.10 gives", "It computed 1.10 × 38.8 = 42.68 vs 42.6 and " + RR_ONLY + ".", "RR", "high"),
    ("O018", ETRNO, "not exactly 1.10", "It computed 1.10 × 38.8 = 42.68 vs 42.6 and " + RR_ONLY + ".", "RR", "high"),
    ("O019", BLL, "1.155 ×", "Its own check gave $134.44 vs $134.4 and it " + RR_ONLY + ".", "RR", "high"),
    ("O020", BLL, "1.155", "It found 1.1545 and rejected the claim because it is 'slightly less than 1.155'.", "RR", "high"),
    ("O021", VNO, "6.252%", "It admitted the value rounds to 6.252% but rejected it as not exact.", "RR", "high"),
    ("O022", VNO, "6.252%", "It computed 6.256% (an arithmetic slip) and rejected 6.252% as not equal.", "RR", "high"),
    ("O023", REGN, "72.704%", "It computed 72.65% (an arithmetic slip) and rejected 72.704% as not exact.", "RR", "high"),
    ("O024", ETRDC, "1.4%", "It treated the 0.8 percentage-point fall as if it were a 0.8% fall and said that is 'far less' than 1.4%; it confused percentage points with percent.", "ME", "high"),
    ("O025", ETRDC, "1.4%", "It treated the 0.8 percentage-point fall as if it were a 0.8% fall and said that is less than 1.4%; it confused percentage points with percent.", "ME", "high"),
    ("O026", CITIR, "6.43", "It read '6.43-fold increase' as applying to the net change (5.43 times) and rejected it.", "UN", "medium"),
    ("O027", AWK14, "Thus, the 2014 decrease was not $3,176", "It argued the $3,176 belongs to 2012 and that the 2014 change was larger.", "UN", "low"),
    ("O028", RE, "4.89", "It found 4.889 and rejected the claim because it is 'slightly below 4.89'.", "RR", "high"),
    ("O029", RE, "4.89", "Its own check gave 1,472.87 vs 1,472.6 and it " + RR_ONLY + ".", "RR", "high"),
    ("O030", MRO, "18.264%", "It computed 18.26% and rejected 18.264% as 'not exactly' right.", "RR", "high"),
    ("O031", VTR, "40.167%", "It computed the decrease correctly as 28.7% from the 2009 base and rejected 40.167%.", "GE", "high"),
    ("O032", VTR, "40.167%", "It computed the decrease correctly as 28.66% from the 2009 base and rejected 40.167%.", "GE", "high"),
    ("O033", ZBH_R, "0.9623", "It computed 0.961 and said it does not match 0.9623.", "GE", "high"),
    ("O034", ZBH_R, "0.9623", "It computed 0.96126 and said it is not 0.9623.", "GE", "high"),
    ("O035", GPN15, "86.6%", "It said the allowance shrank by 86.6%, so 'increase' is the wrong direction.", "UN", "medium"),
    ("O036", GPN15R, "0.134", "Its own check gave -3,814 vs -3,823 and it " + RR_ONLY + ".", "RR", "high"),
    ("O037", GPN17, "46.9%", "It said the allowance fell 46.9%, so an 'increase' is the wrong direction.", "UN", "medium"),
    ("O038", GPN17, "claim of a 46.9% increase", "It said the allowance fell 46.9%, so an 'increase' is the wrong direction.", "UN", "medium"),
    ("O039", STT, "1.52", "It found 1.523 and rejected the claim because it is 'slightly higher' than 1.52.", "RR", "high"),
    ("O040", V12, "1.23342", "It agreed the value is about 1.2334152 and rejected the claim because it is 'slightly different' from 1.23342.", "RR", "high"),
    ("O041", V12, "1.23342", "It said the value rounds to 1.23342 but rejected the claim because the division is not exact.", "RR", "high"),
    ("O042", L3, "0.83", "Its own check gave 230.74 vs 230 and it " + RR_ONLY + ".", "RR", "high"),
    ("O043", EW, "0.814", "Its own check gave $19.48 vs $19.47 and it " + RR_ONLY + ".", "RR", "high"),
    ("O044", AAP16, None, "It refused to link the inventory increase to cash flow from operations because the context has no cash-flow figures.", "UN", "medium"),
    ("O045", ETRDEBT, "not $2,728,092", "It took $2,728,092 to be the 2012 amount itself and rejected it because the 2012 amount is $3,625,459; $2,728,092 is in fact the increase.", "ME", "medium"),
    ("O046", ETRDEBT, "$2,728,092 is higher", "It said the context never mentions $2,728,092, missing that it is exactly 3,625,459 − 897,367.", "ME", "medium"),
    ("O047", LMT05, "800% larger", "It pointed out that 8 times as large is 700% larger, not 800% larger.", "GE", "high"),
    ("O048", LMT05, "not 800", "It pointed out that 8 times as large is not '800% larger' (that would be 9 times).", "GE", "high"),
    ("O049", MMM, "5.6%", "Its own check gave $5,938 vs $5,943 and it rejected the claim only because of the $5 gap.", "RR", "high"),
    ("O050", BLLA, "1.71", "It said the loss shrank to 0.29 times its 2005 size, not 1.71 times.", "GE", "high"),
    ("O051", BLLA, "1.71", "It said the 2006 figure is about 0.29 of the 2005 level, not 1.71 times.", "GE", "high"),
    ("O052", BLLA, "1.71", "It showed that 1.71 × the 2005 figure is nowhere near the 2006 figure.", "GE", "high"),
    ("O053", DRE02, "42.59574%", "It computed the true change, -29.87%, and rejected a +42.6% increase.", "GE", "high"),
    ("O054", HIG, "0.26397", "It computed 0.2641 (an arithmetic slip; the true value is 0.26397) and rejected the claim as not equal.", "RR", "medium"),
    ("O055", AMT, "0.405", "It found 0.4046 and rejected 0.405 as 'not exactly' right.", "RR", "medium"),
    ("O056", AMT, "0.405", "It found 0.4047 and rejected 0.405 as 'not exactly' right.", "RR", "medium"),
    ("O057", DISC, "0.07", "It said the rates are two separate figures, not a single 0.07 multiplier.", "GE", "medium"),
    ("O058", DISC_A, "-0.6 percentage points", "It agreed the change is -0.60 points but objected that an 'absolute change' should have no sign, which is a wording quibble.", "ME", "medium"),
    ("O059", VOD, "0.375", "It said nothing in the table supports a 0.375 adjustment.", "UN", "medium"),
    ("O060", LOC, "92.7%", "It computed 92.6% and rejected 92.7%.", "GE", "medium"),
    ("O061", BKI_R, "1.57", "It found 1.568 and rejected the claim because it is 'slightly below 1.57'.", "RR", "high"),
    ("O062", BKI_DA, "1.254", "It said the $22.9 million difference is not a 1.254× multiplier, although its own check shows 1.254 × 90.0 ≈ 112.9.", "UN", "medium"),
    ("O063", BKI_DA, "1.254", "It said the difference itself is not a 1.254× multiplier.", "UN", "medium"),
    ("O064", NINV, "1.2684", "It admitted the value rounds to 1.2684 but rejected it as not exact.", "RR", "high"),
    ("O065", REV, "not exactly 1.30", "It found 1.303 and rejected 1.30 as not exact.", "RR", "high"),
    ("O066", REV, "1.30 ×", "Its own check gave 19,190.6 vs 19,237.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("O067", REV, "not exactly 1.30", "Its own check gave 19,190.6 vs 19,237.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("O068", COGS, "108.6", "It read the table's bracketed '(108.6)' as a decrease, although cost of goods sold clearly rose from 11,780 to 24,574.", "ME", "high"),
    ("O069", SGA_P, "22.4% increase", "It read the table's '(22.4)' as a negative change, although it also notes the amounts rose from 11,194 to 13,696.", "ME", "high"),
    ("O070", FG, "1.111", "Its own check gave 775.478 vs 775.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("O071", RAW, "4.65%", "It said 4.65% of $1,000 is $46.50, a thousand times smaller than the average.", "GE", "medium"),
    ("O072", DEF, "189%", "Its own check gave $141.75 vs $142 and it " + RR_ONLY + ".", "RR", "high"),
    ("O073", VAL, "183.4", "It said $183.4 million relates to the valuation allowance, not to total foreign deferred tax assets.", "UN", "low"),
    ("O074", ATVI, "13% lower", "It compared the years the wrong way round (2018 against 2019 instead of 2019 against 2018) and so rejected a correct 13% fall.", "ME", "high"),
    ("O075", SM, "13.8%", "It computed 12.8% and rejected 13.8%.", "GE", "high"),
    ("O076", SM, "13.8%", "It computed 12.8% and rejected 13.8%.", "GE", "high"),
    ("O077", SM, "not 13.8%", "It computed 12.8% and rejected 13.8%.", "GE", "high"),
    ("O078", SING, "1.37", "Its own check gave 294.55 vs 295.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("O079", SING, "1.37 times", "Its own check gave 294.55 vs 295.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("O080", SING, "not exactly 1.37", "Its own check gave 294,550 vs 295,500 and it " + RR_ONLY + ".", "RR", "high"),
    ("O081", RD_P, "7.91%", "It rounded 7.914998% up to 7.92% and rejected 7.91%; the true value rounds to 7.91%.", "RR", "high"),
    ("O082", RD_R, "0.921", "Its own check gave $2,990.5 vs $2,990 and it " + RR_ONLY + ".", "RR", "high"),
    ("O083", MAR, "11.22%", "It computed 11.23% (slightly off) and rejected 11.22% as not exact.", "RR", "high"),
    ("O084", MAR_A, "$21.8 million", "It said the $21.8 million fall is for the Marine Services segment only, not the whole company.", "UN", "medium"),
    # ---------------------------------------------------------------- two-NO sheet
    ("T001", ADI_GW_P, "2.602%", "It said the context never mentions goodwill, so it could not confirm the claim.", "UN", "medium"),
    ("T002", ADI_GW_R, "1.02602", "It said no goodwill figures are given, so it could not verify the 1.02602 multiple.", "UN", "medium"),
    ("T003", LIFO_A, "increase in inventory caused by adopting LIFO", "It said $72,789 is the gap between FIFO and LIFO values, not an inventory increase.", "GE", "medium"),
    ("T004", LIFO, "1.056", "It said LIFO inventory is about 0.944 times FIFO, well below 1.056.", "GE", "medium"),
    ("T005", LIFO_A, 'not an "increase in inventories"', "It said $72,789 is the cumulative LIFO reserve, not an inventory increase from adopting LIFO.", "GE", "medium"),
    ("T006", LIFO, "not 1.056", "It said LIFO inventory is about 0.944 times FIFO, not 1.056.", "GE", "medium"),
    ("T007", ZBH08_P, "15.385%", "It computed 13.33% from the 2006 base and rejected 15.385%.", "GE", "high"),
    ("T008", ZBH08_R, "0.84615", "Its own check gave 2.538 vs 2.6 and it rejected 0.84615.", "GE", "high"),
    ("T009", ZBH08_P, "-15.385%", "It computed -13.333% from the 2006 base and rejected -15.385%.", "GE", "high"),
    ("T010", ZBH08_R, "0.84615", "Its own check gave 2.538 vs 2.6 and it rejected 0.84615.", "GE", "high"),
    ("T011", AWK12_P, '"2019"', "It agreed with the 23.81% but rejected the claim because of the 2019 year.", "GE", "medium"),
    ("T012", AWK12_R, "0.762", "It swapped which balance belongs to 2012 (getting 1.313) and also noted the odd 2019 reference.", "UN", "medium"),
    ("T013", INTC_P, "19.732%", "It found 19.733% and rejected 19.732% as not equal.", "RR", "high"),
    ("T014", INTC_R, "0.19732", "It found 0.19732475 and rejected 0.19732 because the exact value is slightly higher.", "RR", "high"),
    ("T015", ETR11, "50.3 %", "It said the wholesale change is not given, but in this 'change in net revenue' table the $27.7 million is itself the wholesale change.", "ME", "medium"),
    ("T016", ETR11H, "roughly half", "It said the wholesale change is not given, but in this 'change in net revenue' table the $27.7 million is itself the wholesale change.", "ME", "medium"),
    ("T017", ETRAR, "not a decrease", "It said the cash flow became less negative, i.e. it increased, so it did not decrease.", "GE", "medium"),
    ("T018", ETRAR_R, "not a decline", "It said the cash flow improved (became less negative), so it did not decline.", "GE", "medium"),
    ("T019", CITI407, "repurchase reserve", "It agreed with the $407 million but refused because the context does not name the repurchase reserve.", "UN", "medium"),
    ("T020", CITIR, "The question conflates", "It read '6.43-fold increase' as applying to the net change (5.43 times) and rejected it.", "UN", "medium"),
    ("T021", ZBH_P, "3.874%", "It computed 3.875% (slightly off) and rejected 3.874% as not exact.", "RR", "high"),
    ("T022", ZBH_R, "0.9623", "It computed 0.9613 and said it is not 0.9623.", "GE", "high"),
    ("T023", CNC_A, "not $165 million", "It computed a $145 million fall and rejected $165 million.", "GE", "high"),
    ("T024", CNC_P, "27.2%", "It computed 23.9% and rejected 27.2%.", "GE", "high"),
    ("T025", CNC_A, "not $165 million", "It computed a $145 million fall and rejected $165 million.", "GE", "high"),
    ("T026", CNC_P, "27.2%", "It computed 23.9% and rejected 27.2%.", "GE", "high"),
    ("T027", CNC_A, "$165 million stated", "It computed a $145 million fall and rejected $165 million.", "GE", "high"),
    ("T028", CNC_P, "not 27.2%", "It computed 23.89% and rejected 27.2%.", "GE", "high"),
    ("T029", GPN15, "86.6 %", "It said the balance shrank in size, so it did not 'increase' by 86.6%.", "UN", "medium"),
    ("T030", GPN15R, "0.134", "Its own check gave -3,813.7 vs -3,823 and it " + RR_ONLY + ".", "RR", "high"),
    ("T031", CDNS_P, "3.431 %", "It computed 3.44% (an arithmetic slip; the true value is 3.4305%) and rejected 3.431% as not equal.", "RR", "medium"),
    ("T032", CDNS_R, "1.03431", "It computed 1.03430 (rounding down too early) and rejected 1.03431.", "RR", "high"),
    ("T033", AES02_A, "$3,315 million drop", "It agreed with the $3,315 million fall but refused because the context does not tie it to equity-method investments.", "UN", "medium"),
    ("T034", AES02_P, "53.93%", "It refused because the context does not tie the revenues to equity-method investments.", "UN", "medium"),
    ("T035", EW_P, "18.64%", "It computed 18.63% (slightly off) and rejected 18.64% as not precise.", "RR", "high"),
    ("T036", EW, "0.814", "Its own check gave $19.48 vs $19.47 and it " + RR_ONLY + ".", "RR", "high"),
    ("T037", JPM_P, "2.676%", "It computed 2.678% (an arithmetic slip) and rejected 2.676%.", "RR", "high"),
    ("T038", JPM_R, "1.02676", "It computed 1.026766 (slightly off) and rejected 1.02676 as not exact.", "RR", "high"),
    ("T039", BLK_P, "3.656", "It computed -3.53% against the 2014 value and rejected -3.656%.", "GE", "medium"),
    ("T040", BLK_R, "0.96344", "It said no 2014 FX impact is given (in fact the -13,326 row is the 2013→2014 change) and could not verify the multiplier.", "GE", "medium"),
    ("T041", BLK_P, "3.656", "It computed -3.53% against the 2014 value and rejected -3.656%.", "GE", "medium"),
    ("T042", BLK_R, "0.96344", "It said no 2014 FX impact is given and could not verify the multiplier.", "GE", "medium"),
    ("T043", BLK_P, "3.656", "It computed -3.907% against the 2013 value and rejected -3.656%.", "GE", "medium"),
    ("T044", BLK_R, "0.96344", "It showed 0.96344 × 377,837 ≈ 364,026, nowhere near the -13,326 FX impact.", "GE", "medium"),
    ("T045", AES01_P, "0 % change", "It computed about a 30% change and rejected 0%.", "GE", "high"),
    ("T046", AES01_R, "1.00×", "It said the -28 change is not 1.00 times the -93 balance.", "GE", "high"),
    ("T047", DRE02, "42.59574%", "It computed the true change, -29.9%, and rejected a 42.6% increase.", "GE", "high"),
    ("T048", DRE02R, "0.701", "Its own check gave $161,207 vs $161,272 and it " + RR_ONLY + ".", "RR", "high"),
    ("T049", DRE02, "42.59574%", "It computed the true change, -29.9%, and rejected 42.6%.", "GE", "high"),
    ("T050", DRE02R, "0.701", "Its own check gave $161,207 vs $161,272 and it " + RR_ONLY + ".", "RR", "high"),
    ("T051", VOD_P, "37.5 %", "It said the context has no €9 million adjusted figure.", "UN", "medium"),
    ("T052", VOD, "0.375", "It said the table shows no adjustment factor of 0.375.", "UN", "medium"),
    ("T053", VOD17, "265 %", "It said there is no €95 million charge in the context (and that a 265% decrease is odd).", "UN", "medium"),
    ("T054", VOD17, "2.65", "It said there is no €95 million charge in the context to adjust the figure.", "UN", "medium"),
    ("T055", VOD17, "combination charge", "It said the €95 million charge is not in the context, so the claim cannot be verified.", "UN", "medium"),
    ("T056", VOD17, "265%", "It said the €95 million charge is not in the context, so the 265% cannot be validated.", "UN", "medium"),
    ("T057", BKI_P, "36.3%", "It computed 36.25% (slightly off) and rejected 36.3%.", "GE", "medium"),
    ("T058", BKI_R, "1.57", "It found 1.568 and rejected the claim because it is 'slightly less than 1.57'.", "RR", "high"),
    ("T059", TRVL, "of the 2019 revenue is 0.913", "It computed 91.3% of the 2019 revenue (5,925) and said that is not the average.", "GE", "medium"),
    ("T060", TRVL_R, "0.915", "It computed 0.915 × 2019 revenue (5,938) and said that is not the average.", "GE", "high"),
    ("T061", TRVL, "91.3%", "It computed 91.3% of the 2019 revenue (5,929) and said that is not the average.", "GE", "medium"),
    ("T062", TRVL_R, "0.915", "It computed 0.915 × 2019 revenue (5,944) and said that is not the average.", "GE", "high"),
    ("T063", TRVL, "91.3%", "It computed 91.3% of the 2019 revenue (5,925) and said that is not the average.", "GE", "medium"),
    ("T064", TRVL_R, "0.915", "It computed 0.915 × 2019 revenue (5,938) and said that is not the average.", "GE", "high"),
    ("T065", SGA_P, "22.4% decrease", "It read the table's '(22.4)' as a 22.4% decrease, although SG&A rose from 11,194 to 13,696.", "ME", "high"),
    ("T066", SGA_R, "1.22", "It found 1.224 and rejected 1.22 as not exact.", "RR", "high"),
    ("T067", SGA_P, "not an increase", "It read the table's '(22.4)' as a decrease, although SG&A rose from 11,194 to 13,696.", "ME", "high"),
    ("T068", SGA_R, "1.22 ×", "Its own check gave $13,657k vs $13,696k and it " + RR_ONLY + ".", "RR", "high"),
    ("T069", BLDG_P, "1.8% decrease", "It compared 2019 with 2018 (a 3.51% fall) instead of the average with 2018, so it rejected a correct 1.8%.", "ME", "medium"),
    ("T070", BLDG_R, "0.98", "It used the 2019 value (0.9649 × 2018) instead of the average, which is 0.982 × 2018.", "ME", "medium"),
    ("T071", FG_P, "111.1%", "Its own check gave 775.48 vs 775.5 and it " + RR_ONLY + ".", "RR", "high"),
    ("T072", FG, "1.111 times", "It rounded its own product to 775 and said that is not 775.5.", "RR", "high"),
    ("T073", RAW, "of $1,000 is $46.5", "It said 4.65% of $1,000 is $46.50, far smaller than the $46,500 average.", "GE", "medium"),
    ("T074", RAW, "0.0465 by $1,000", "It said 0.0465 × $1,000 is $46.50, not the $46,500 average.", "GE", "medium"),
    ("T075", RAW, "4.65% of $1,000", "It said 4.65% of $1,000 is $46.50, a thousand times smaller than the average.", "GE", "medium"),
    ("T076", RAW, "0.0465 × $1,000", "It said 0.0465 × $1,000 is $46.50, not the $46,500 average.", "GE", "medium"),
    ("T077", ATVI, "13% lower", "It mixed up which year the claim referred to (saying 2018 is not 13% lower than 2019) and rejected a correct 13% fall.", "ME", "medium"),
    ("T078", ATVI_R, "0.985", "Its own check gave $6,392 vs $6,393 and it " + RR_ONLY + ".", "RR", "medium"),
    ("T079", ATVI, "not exactly 13%", "It computed 12.72% and rejected 13% as 'not exactly' right.", "RR", "high"),
    ("T080", ATVI_R, "0.985", "Its own check gave $6,391.67 vs $6,393 and it " + RR_ONLY + " (it even blames rounding).", "RR", "medium"),
    ("T081", AOCI, "of the 2018 ending balance is 0.457", "Its own check gave -5,582.7 vs -5,585 and it " + RR_ONLY + ".", "RR", "high"),
    ("T082", AOCI_R, "0.46 ×", "Its own check gave -5,619.36 vs -5,585 and it rejected the claim; 0.457 rounds to 0.46.", "RR", "high"),
    ("T083", AOCI, "45.7%", "Its own check gave -5,582.52 vs -5,585 and it " + RR_ONLY + ".", "RR", "high"),
    ("T084", AOCI_R, "0.46×", "Its own check gave -5,619.36 vs -5,585 and it rejected the claim; 0.457 rounds to 0.46.", "RR", "high"),
]


def main():
    rd = lambda f: pd.read_csv(os.path.join(A, f), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sheets = {"main": rd("flip_manual_sheet.csv").set_index("row_id"),
              "twoNO": rd("flip_manual_sheet_twoNO.csv").set_index("row_id")}
    ids = [r[0] for r in ROWS]
    assert len(ids) == len(set(ids)) == 168, "need 168 unique rows"
    assert set(ids) == set(sheets["main"].index) | set(sheets["twoNO"].index)
    out = []
    for rid, spec, key, complaint, v, conf in ROWS:
        sh = "main" if rid.startswith("O") else "twoNO"
        r = sheets[sh].loc[rid]
        step1 = "not found" if key is None else f'{spec["cl"]}. Quoted: "{quote(r["reasoning"], key)}"'
        out.append({"sheet": sh, "row_id": rid, "question_id": r["question_id"], "model": r["model"],
                    "framing": r["framing"], "step1_claim": step1,
                    "step2_true_value": "; ".join(x["text"] for x in spec["calcs"]),
                    "step3_comparison": comparison(spec), "step4_complaint": complaint,
                    "verdict": V[v], "confidence": conf})
    df = pd.DataFrame(out)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT}: {len(df)} rows")


if __name__ == "__main__":
    main()
