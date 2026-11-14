"""
lk_year_check.py -- write the model-assisted year check (amendment 4) and compare it with the code screen.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\likert\\lk_year_check.py

VERDICTS below were made by Claude Opus 5.5 (claude-opus-5-5) in a Claude Code session, reading each question's context,
gold program and TRUE statement (no API call).  For each question: (a) are the program's two values the values for the
periods the question names; (b) which is earlier / later; (c) do the direction and size of the TRUE statement match.
PASS rows take earlier/later from the program's base/other value (checked against the context); FAIL/UNCLEAR rows record
what the context shows.  Writes analysis/likert/year_check.csv (refuses to overwrite) and year_check_compare.txt.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lk_common as lk  # noqa: E402

OUT = os.path.join(lk.HERE, "year_check.csv")

# question_id: (verdict, earlier_value, earlier_period, later_value, later_period, reason)
NOT_PASS = {
    "ZBH/2008/page_70.pdf-1": ("FAIL", "3.0", "2006", "2.6", "2007",
        "Context: 2006 = 3.0, 2007 = 2.6, so 2006->2007 is a decrease; the program divides by 2.6 (the 2007 value), so the TRUE statement says 'increased by 0.4'."),
    "C/2008/page_111.pdf-4": ("FAIL", "1470", "2009", "1328", "2010",
        "Context: 2009 = 1470, 2010 = 1328 (decrease); the program divides by 1328 (2010), so the TRUE statement says 'increased by 142'."),
    "KIM/2010/page_103.pdf-2": ("FAIL", "3.16", "2009", "5.73", "2010",
        "Program uses 5.73 (2010) as the base and 3.16 (2009) as the later value: direction reversed; the question's 2009 growth would need the 2008 value (table garbled: 3.82 unlabelled)."),
    "EW/2016/page_92.pdf-2": ("FAIL", "4.5", "2017", "4.0", "2019 (as labelled)",
        "Context labels 4.0 as 2019 (table garbled, no 2018 value shown); the question asks 2017->2018."),
    "ETR/2013/page_28.pdf-1": ("FAIL", "58.7", "2012", "57.9", "2013",
        "Context: 2012 = 58.7%, 2013 = 57.9% (decrease); the program divides by 57.9 (2013), so the TRUE statement says 'increased by 0.8'."),
    "VRTX/2006/page_71.pdf-1": ("UNCLEAR", "407.5", "2005", "761.8", "2006",
        "Years and direction correct, but the context itself states the change as 'an increase of $354.2 million' while the values give 354.3: the TRUE absolute statement (354.3) contradicts a figure stated in the context."),
    "VTR/2006/page_88.pdf-4": ("FAIL", "372725", "2009", "265915", "2010",
        "Context (garbled table): 2009 = 372725, 2010 = 265915 (decrease); the program divides by 265915 (2010), so the TRUE statement says 'increased'."),
    "DRE/2002/page_30.pdf-3": ("FAIL", "229967", "2001", "161272", "2002",
        "Context: 2001 = 229967, 2002 = 161272 (decrease); the program divides by 161272 (2002), so the TRUE statement says 'increased by 68695'."),
    "AMT/2010/page_113.pdf-1": ("FAIL", "99.1", "2008", "40.1", "2009",
        "Wrong periods: the program uses 40.1 (2009) and 62.7 (2010); the question asks 2008 (99.1) -> 2009 (40.1), a decrease."),
    "JKHY/2015/page_20.pdf-2": ("FAIL", "100.00", "2010", "136.78", "2011",
        "Wrong periods: the program uses 136.78 (2011) and 148.10 (2012); the question asks 2010 (100.00) -> 2011 (136.78)."),
}

# PASS rows: period labels as read in the context (earlier, later); notes where something is worth knowing
PASS_PERIODS = {
    "ETR/2008/page_313.pdf-3": ("2007", "2008", "question names 2008 only; context compares 2008 with 2007"),
    "STT/2008/page_116.pdf-1": ("2007", "2008", ""),
    "FIS/2016/page_64.pdf-4": ("2015", "2016", "question names no year; context has only 2015 and 2016"),
    "BKNG/2015/page_38.pdf-2": ("2014", "2015", ""),
    "RE/2012/page_31.pdf-4": ("2011", "2012", ""),
    "FIS/2016/page_64.pdf-3": ("2015", "2016", ""),
    "ADI/2016/page_61.pdf-2": ("2015", "2016", ""),
    "UA/2011/page_70.pdf-2": ("2010", "2011", ""),
    "LMT/2013/page_89.pdf-1": ("2012", "2013", ""),
    "GS/2013/page_47.pdf-2": ("2012", "2013", "question names 2013 only"),
    "MA/2010/page_107.pdf-1": ("2008", "2009", ""),
    "LMT/2012/page_46.pdf-2": ("2011", "2012", "question names 2012 only"),
    "ETR/2004/page_216.pdf-4": ("2001", "2002", "table linearisation garbled but 2002 = 18854, 2001 = 3812 are labelled"),
    "DRE/2008/page_29.pdf-3": ("2006", "2007", ""),
    "CME/2012/page_100.pdf-3": ("2011", "2012", ""),
    "AWK/2012/page_118.pdf-3": ("January 1 2010", "December 31 2012", "garbled table: 25621 is the Jan 1 2010 column, 19520 the Dec 31 2012 balance"),
    "LMT/2012/page_43.pdf-4": ("2010", "2011", "question names 2011 only"),
    "STT/2013/page_71.pdf-1": ("2012", "2013", ""),
    "ADI/2019/page_77.pdf-2": ("2018", "2019", "question names 2019 only"),
    "AON/2014/page_45.pdf-3": ("2013", "2014", ""),
    "C/2009/page_195.pdf-1": ("2008", "2009", "values are beginning-of-year allowances"),
    "MMM/2007/page_39.pdf-2": ("2006", "2007", "net cash used shown as negatives; magnitudes 2061 -> 2547"),
    "LMT/2016/page_52.pdf-3": ("2014", "2015", ""),
    "GS/2013/page_193.pdf-1": ("2012", "2013", ""),
    "STT/2013/page_175.pdf-3": ("2012", "2013", ""),
    "CE/2009/page_35.pdf-2": ("October 2009", "December 2009", "periods are months; generic period phrase"),
    "BLL/2007/page_75.pdf-2": ("2005", "2006", ""),
    "VNO/2010/page_173.pdf-1": ("2008", "2009", "garbled table: 1177978 is the Dec 31 2008 column"),
    "ETFC/2007/page_135.pdf-1": ("2005", "2006", ""),
    "LMT/2016/page_83.pdf-4": ("2015", "2016", ""),
    "RCL/2018/page_38.pdf-1": ("12/2014", "12/2015", ""),
    "AON/2010/page_55.pdf-2": ("2009", "2010", ""),
    "AMT/2006/page_31.pdf-3": ("Q4 2006 high", "22 Feb 2007 close", "period phrase 'Between 2006 and 2007' is coarse but in the right order"),
    "IPG/2017/page_49.pdf-2": ("2016", "2017", ""),
    "MRO/2012/page_39.pdf-3": ("2010", "2012", ""),
    "ZBH/2008/page_84.pdf-2": ("2007", "2008", ""),
    "STT/2006/page_96.pdf-4": ("2004", "2005", "values are interest RATES: the absolute change is in percentage points"),
    "CNC/2005/page_39.pdf-1": ("2003", "2004", ""),
    "IP/2009/page_38.pdf-1": ("2008", "2009", ""),
    "MRO/2009/page_127.pdf-1": ("2008", "2009", ""),
    "STT/2006/page_96.pdf-1": ("2004", "2006", "values are interest RATES: the absolute change is in percentage points"),
    "V/2013/page_110.pdf-1": ("December 2011", "July 2012", ""),
    "CDNS/2016/page_76.pdf-1": ("January 3 2015", "December 31 2016", ""),
    "AES/2002/page_117.pdf-1": ("2001", "2002", ""),
    "GPN/2008/page_92.pdf-2": ("2006", "2007", ""),
    "AWK/2018/page_162.pdf-3": ("January 1 2018", "December 31 2018", "question names 2018 only"),
    "EW/2013/page_83.pdf-2": ("2012", "2013", ""),
    "ETR/2008/page_130.pdf-4": ("2011", "2012", "debt maturities due in two different years, compared as a change"),
    "JPM/2013/page_124.pdf-2": ("2012", "2013", ""),
    "STT/2009/page_122.pdf-1": ("2008", "2009", ""),
    "GIS/2018/page_39.pdf-1": ("2017", "2018", "context mentions a '$462 million increase', consistent with 461.9"),
    "FRT/2010/page_123.pdf-2": ("2009", "2010", "garbled table, values labelled 2009 and 2010"),
    "MRO/2006/page_61.pdf-1": ("2004", "2006", "small base (0.5) gives 1880%"),
    "ANSS/2008/page_85.pdf-1": ("January 1 2008", "December 31 2008", "question names 2008 only"),
    "ETR/2011/page_316.pdf-1": ("2010", "2011", ""),
    "VLO/2012/page_27.pdf-1": ("12/2007", "12/2012", ""),
    "MAS/2018/page_73.pdf-1": ("2017", "2018", "values are PERCENTAGES (asset allocation 28% -> 49%): the absolute change is 21 percentage points"),
    "MA/2009/page_115.pdf-1": ("2011", "2012", "expected future payments"),
    "CE/2011/page_17.pdf-3": ("2009", "2010", ""),
    "ETR/2007/page_36.pdf-1": ("2005", "2006", ""),
    "SWKS/2011/page_112.pdf-2": ("October 1 2010", "September 30 2011", "question names 2011 only"),
    "DRE/2012/page_31.pdf-1": ("2011", "2012", "question names 2012 only"),
    "SWKS/2010/page_105.pdf-3": ("2009", "2010", ""),
    "ETR/2016/page_396.pdf-4": ("2015", "2016", "question names 2016 only"),
    "CE/2011/page_17.pdf-2": ("2009", "2010", ""),
    "MRO/2011/page_38.pdf-1": ("2009", "2011", "'since 2009': latest year in the context is 2011"),
    "FIS/2006/page_88.pdf-4": ("2005", "2006", ""),
    "IPG/2014/page_37.pdf-2": ("2013", "2014", ""),
    "CMCSA/2015/page_150.pdf-2": ("2014", "2015", ""),
    "77191f82-0a18-4050-8911-bff9f1a401d9": ("2018", "2019", ""),
    "c065451d-f348-422a-bc61-940a3ecca042": ("2018", "2019", ""),
    "3597746f-7238-4a6c-a6eb-531daed6548a": ("2018", "2019", "context change column shows (108.6) for a cost increase"),
    "09be2281-6e4c-49d5-8131-798d29492337": ("2018", "2019", "context change column shows (22.4) for a cost increase"),
    "6de8a59a-e05e-4ff0-9c45-da1e4ebfb463": ("2018", "2019", ""),
    "df030358-1bf7-43aa-b159-2621b54c812b": ("2018", "2019", "context states the decrease of $21.8 million"),
}


def code_screen(r, question):
    """The heuristic screen run after the first pilot: years of the two values from 'of YEAR is VALUE' patterns."""
    ctx = r.user_message.split("\n\nQuestion")[0]
    qy = sorted(set(re.findall(r"\b(?:19|20)\d\d\b", question)))

    def fmt(x):
        x = float(x)
        return {f"{x:g}", f"{x:,.2f}", f"{x:.2f}", f"{x:,.1f}", f"{x:.1f}", f"{x:,.0f}" if x == int(x) else "zz"}

    def year_of(val):
        ys = set()
        for s in fmt(val):
            for m in re.finditer(r"of (?:\w+ \d+ , )?((?:19|20)\d\d) is \$? ?\(?" + re.escape(s) + r"\b", ctx):
                ys.add(m.group(1))
        return ys
    yo, yn = year_of(r.old), year_of(r.new)
    if len(yo) == 1 and len(yn) == 1 and len(qy) == 2:
        return "PASS" if (yo.pop(), yn.pop()) == (qy[0], qy[1]) else "FAIL"
    return ""


def main():
    if os.path.exists(OUT):
        sys.exit("year_check.csv already exists - not overwriting.")
    v = lk.rc.rd(os.path.join(lk.HERE, "variants.csv"))
    el = lk.rc.rd(os.path.join(lk.HERE, "eligible_likert.csv")).set_index("question_id")
    t = v[(v.condition == "TRUE") & (v.framing == "absolute")]
    assert set(t.question_id) == set(NOT_PASS) | set(PASS_PERIODS) and not set(NOT_PASS) & set(PASS_PERIODS)
    rows = []
    for r in t.itertuples():
        if r.question_id in NOT_PASS:
            vd, ev, ep, lv, lp, why = NOT_PASS[r.question_id]
        else:
            ep, lp, note = PASS_PERIODS[r.question_id]
            vd, ev, lv = "PASS", r.old, r.new
            why = "values match the periods; direction and size match the TRUE statement" + (f" ({note})" if note else "")
        rows.append({"question_id": r.question_id, "verdict": vd, "earlier_value": ev, "earlier_period": ep,
                     "later_value": lv, "later_period": lp, "reason": why,
                     "code_screen": code_screen(r, el.loc[r.question_id, "question"])})
    yc = pd.DataFrame(rows)
    yc.drop(columns="code_screen").to_csv(OUT, index=False, encoding="utf-8-sig")
    dec = yc[yc.code_screen != ""]
    dis = dec[(dec.code_screen == "PASS") != (dec.verdict == "PASS")]
    lab = lk.rc.rd(os.path.join(lk.ROOT, "analysis", "ai_rater", "flip_final_labels.csv"))
    v2 = lk.rc.rd(os.path.join(lk.ROOT, "analysis", "equivalence_v2", "question_equivalence_v2.csv"))
    eq = set(v2[v2.group == "EQUIVALENT"].question_id)
    ge = lab[(lab.final_verdict == "GENERATOR_ERROR") & lab.question_id.isin(eq)]
    bad = set(yc[yc.verdict != "PASS"].question_id)
    rng = np.random.default_rng(lk.SEED)
    sample = sorted(rng.choice(sorted(yc[yc.verdict == "PASS"].question_id), 10, replace=False))
    L = ["=== Year check (amendment 4): model-assisted check (Claude Opus 5.5), author verification pending ===",
         f"verdicts: {yc.verdict.value_counts().to_dict()}",
         f"code screen decided {len(dec)} questions; disagreements with the model check: {len(dis)}"]
    L += [f"  {r.question_id}: code {r.code_screen}, model {r.verdict}" for r in dis.itertuples()]
    L += [f"GENERATOR_ERROR labels on EQUIVALENT-v2 questions: {len(ge)} labels on {ge.question_id.nunique()} questions; "
          f"on year-check FAIL/UNCLEAR questions: {int(ge.question_id.isin(bad).sum())} labels on "
          f"{ge[ge.question_id.isin(bad)].question_id.nunique()} questions; "
          f"on questions outside the Likert set: {int((~ge.question_id.isin(set(yc.question_id))).sum())} labels"]
    L += [f"  {r.question_id} {r.model} {r.framing}" for r in ge[ge.question_id.isin(bad)].itertuples()]
    L += ["random PASS sample (default_rng(20261026)): " + ", ".join(sample)]
    open(os.path.join(lk.HERE, "year_check_compare.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
