"""
verify_tool.py -- check the AI's step-by-step verdicts on the verification sample (option C). NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\verify_tool.py        (opens http://127.0.0.1:8770)

One row at a time, in a shuffled order (seed 20261004).  For each row the page shows the framing in
plain words, the model's answers to all three framings, the context, the model's reasoning, the AI's
Steps 1-4 and the AI verdict.  Click "Agree" or one of the four verdicts, add notes, then "Next".
Until you press Next you may change your choice.

Writes ONLY analysis/ai_rater/verification.csv (backed up to analysis/backup/ at every launch), after
every click, through a temp file + rename.  Reads flip_ai_explained.csv and the two flip sheets.
The row's source, old_label and the model name are never shown.
Keys: A = agree, 1-4 = verdicts, Enter = next (Ctrl+Enter inside the notes box).
"""
import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICTS = ["ROUNDING_REJECTION", "GENERATOR_ERROR", "MODEL_ERROR", "UNCLEAR"]
FRAMINGS = ["absolute", "relative", "ratio"]
PLAIN = {"absolute": "absolute (dollar amount)", "relative": "relative (percentage)", "ratio": "ratio (multiplier)"}
SEED = 20261004
COLS = ["sheet", "row_id", "source", "ai_verdict_explained", "my_verdict", "agreed", "my_notes"]
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding=ENC)


class VerifyError(Exception):
    def __init__(self, msg, code=409):
        super().__init__(msg)
        self.code = code


def _first_number(s):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group()) if m else None


def finqa_answer_text(ans, exe):
    """FinQA keeps a rounded display answer ("-19%") and an exact value (exe_ans).  For percentage
    answers exe_ans is sometimes a fraction (-0.18638) and sometimes already a percentage (42.59574,
    when the program multiplies by 100).  Decide which by comparing with the rounded answer."""
    if isinstance(exe, bool) or not isinstance(exe, (int, float)):
        return f"{ans}  (exact: {exe})"
    shown = _first_number(ans)
    if "%" in str(ans) and shown is not None and abs(exe * 100 - shown) < abs(exe - shown):
        return f"{ans}  (exact: {exe}, i.e. {exe * 100:.6g}%)"
    if "%" in str(ans):
        return f"{ans}  (exact: {exe}%)"
    return f"{ans}  (exact: {exe})"


def dataset_info(finqa_path, tatqa_path, ids):
    """Original question, the dataset's answer and its calculation, straight from the raw benchmark files.
    This is what the question GENERATOR was given; the answering models never saw it."""
    out = {}
    with open(finqa_path, encoding="utf-8") as fh:
        for e in json.load(fh):
            if e["id"] in ids:
                qa = e["qa"]
                out[e["id"]] = {"bench": "FinQA", "question": qa.get("question", ""),
                                "answer": finqa_answer_text(qa.get("answer", ""), qa.get("exe_ans", "")),
                                "formula": "program: " + qa.get("program", "")}
    with open(tatqa_path, encoding="utf-8") as fh:
        for rec in json.load(fh):
            for q in rec["questions"]:
                if q["uid"] in ids:
                    a = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
                    scale = f'  (scale: {q["scale"]})' if q.get("scale") else ""
                    out[q["uid"]] = {"bench": "TAT-QA", "question": q.get("question", ""),
                                     "answer": ", ".join(str(x) for x in a) + scale,
                                     "formula": "derivation: " + q.get("derivation", "")}
    return out


class Store:
    def __init__(self, path, explained, sheet1, sheet2, backup_dir, finqa=None, tatqa=None, results=None):
        self.path = path
        os.makedirs(backup_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest, n = os.path.join(backup_dir, f"verification_{stamp}.csv"), 1
        while os.path.exists(dest):                       # never overwrite an earlier backup
            n += 1
            dest = os.path.join(backup_dir, f"verification_{stamp}_{n}.csv")
        shutil.copy2(path, dest)

        self.df = rd(path)
        missing = [c for c in COLS if c not in self.df.columns]
        if missing:
            sys.exit(f"{path}: missing columns {missing}")
        ex = rd(explained).set_index(["sheet", "row_id"])
        sheets = {"main": rd(sheet1).set_index("row_id"), "twoNO": rd(sheet2).set_index("row_id")}
        qids = {sheets[r.sheet].loc[r.row_id, "question_id"] for r in self.df.itertuples()
                if r.row_id in sheets.get(r.sheet, pd.DataFrame()).index}
        info = dataset_info(finqa, tatqa, qids) if finqa and tatqa else {}
        # the model's answer AND reasoning for every framing, straight from the experiment results
        res = {}
        if results:
            for x in rd(results).itertuples():
                res[(x.question_id, x.model, x.framing_type)] = (x.answer, x.reasoning)
        self.view = {}
        for r in self.df.itertuples():
            key = (r.sheet, r.row_id)
            if key not in ex.index or r.row_id not in sheets.get(r.sheet, pd.DataFrame()).index:
                sys.exit(f"row {key} not found in the explained file or the sheets")
            e, s = ex.loc[key], sheets[r.sheet].loc[r.row_id]
            if e["verdict"] != r.ai_verdict_explained:
                sys.exit(f"row {key}: ai_verdict_explained differs from flip_ai_explained.csv")
            answers = dict(p.split("=") for p in s["other_answers"].split("; ") if "=" in p)
            answers[s["framing"]] = s["answer"] if "answer" in s.index else "NO"
            m = re.match(r'(.*?)\. Quoted: "(.*)"$', e["step1_claim"], re.S)
            claim, claim_quote = (m.group(1), m.group(2)) if m else (e["step1_claim"], "")
            versions = []
            for f in FRAMINGS:
                ans, why = res.get((s["question_id"], s["model"], f), (answers.get(f, "?"), ""))
                versions.append({"framing": PLAIN[f], "answer": ans, "judged": f == s["framing"],
                                 "reasoning": s["reasoning"] if f == s["framing"] else why,
                                 "claim": claim if f == s["framing"] else ""})
            self.view[key] = {
                "framing": s["framing"], "framing_plain": PLAIN.get(s["framing"], s["framing"]),
                "dataset": s["dataset"],
                "answers": versions, "claim": claim, "claim_quote": claim_quote,
                "context": s["context"], "reasoning": s["reasoning"],
                "annotation": info.get(s["question_id"]) or {"bench": "", "question": "(not found in the raw dataset)",
                                                             "answer": "", "formula": s.get("operands_note", "")},
                "steps": [e["step1_claim"], e["step2_true_value"], e["step3_comparison"], e["step4_complaint"]],
                "ai_verdict": e["verdict"], "confidence": e["confidence"],
            }
        self.order = list(range(len(self.df)))
        random.Random(SEED).shuffle(self.order)

    def write(self, df):
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), suffix=".tmp")
        os.close(fd)
        try:
            with open(tmp, "w", encoding=ENC, newline="") as fh:
                df.to_csv(fh, index=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)                   # atomic: a crash cannot leave a half-written file
        except PermissionError:
            os.path.exists(tmp) and os.remove(tmp)
            raise VerifyError("Cannot save: close verification.csv in Excel and click again.", 500)
        except Exception:
            os.path.exists(tmp) and os.remove(tmp)
            raise

    def update(self, pos, **cols):
        new = self.df.copy()
        for k, v in cols.items():
            new.at[pos, k] = v
        self.write(new)                                   # memory follows only after a successful write
        self.df = new


class Tool:
    def __init__(self, store):
        self.s = store
        self.hold = None                                  # row picked this session, waiting for "Next"
        self.lock = threading.RLock()

    def current(self):
        if self.hold is not None:
            return self.hold
        for pos in self.s.order:
            if self.s.df.at[pos, "my_verdict"] == "":
                return pos
        return None

    def done(self):
        return int((self.s.df["my_verdict"] != "").sum())

    def state(self):
        with self.lock:
            pos, total = self.current(), len(self.s.df)
            if pos is None:
                return {"stage": "done", "progress": {"done": self.done(), "total": total}}
            r = self.s.df.loc[pos]
            out = {"stage": "pick" if r["my_verdict"] == "" else "picked",
                   "token": f"{r['sheet']}:{r['row_id']}", "progress": {"done": self.done(), "total": total},
                   "row": self.s.view[(r["sheet"], r["row_id"])]}
            if r["my_verdict"]:
                out.update(my_verdict=r["my_verdict"], agreed=r["agreed"], notes=r["my_notes"])
            return out

    def _cur(self, token):
        pos = self.current()
        if pos is None:
            raise VerifyError("Nothing left to verify.")
        if token != f"{self.s.df.at[pos, 'sheet']}:{self.s.df.at[pos, 'row_id']}":
            raise VerifyError("This page is out of date (another tab?). Reloaded.")
        return pos

    def pick(self, token, choice):
        with self.lock:
            pos = self._cur(token)
            ai = self.s.df.at[pos, "ai_verdict_explained"]
            if choice == "AGREE":
                mine = ai
            elif choice in VERDICTS:
                mine = choice
            else:
                raise VerifyError("Invalid choice.", 400)
            self.s.update(pos, my_verdict=mine, agreed="TRUE" if mine == ai else "FALSE")
            self.hold = pos
            return self.state()

    def notes(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.s.df.at[pos, "my_verdict"] == "":
                raise VerifyError("Choose Agree or a verdict first.")
            clean = "\n".join(l.rstrip() for l in str(text).strip().splitlines())   # no trailing spaces
            self.s.update(pos, my_notes=clean)
            return self.state()

    def next(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.s.df.at[pos, "my_verdict"] == "":
                raise VerifyError("Choose Agree or a verdict first.")
            if text is not None:
                self.notes(token, text)
            self.hold = None
            return self.state()


class Handler(BaseHTTPRequestHandler):
    tool = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, json.dumps(self.tool.state()))
        else:
            self._send(404, "{}")

    def do_POST(self):
        if self.headers.get("X-Verify-Tool") != "1":      # blocks cross-site form posts to localhost
            return self._send(403, json.dumps({"error": "forbidden"}))
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            t, tok = self.tool, body.get("token")
            if self.path == "/api/pick":
                st = t.pick(tok, body.get("choice"))
            elif self.path == "/api/notes":
                st = t.notes(tok, body.get("notes", ""))
            elif self.path == "/api/next":
                st = t.next(tok, body.get("notes"))
            else:
                return self._send(404, "{}")
            self._send(200, json.dumps(st))
        except VerifyError as e:
            self._send(e.code, json.dumps({"error": str(e), "state": self.tool.state()}))
        except Exception as e:
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}", "state": self.tool.state()}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Verify AI verdicts</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2230;--mut:#5b6577;--line:#d9dde5;--acc:#2456d6;--sel:#dbe6ff;--hi:#fff3d6;--warn:#b25e00;--yes:#157347;--no:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#14171d;--card:#1d222b;--ink:#e8ebf1;--mut:#9aa4b5;--line:#343b49;--acc:#6f9bff;--sel:#27386a;--hi:#3a3220;--warn:#f0a24a;--yes:#4cc38a;--no:#ff7b72}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px}
.defs{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;font-size:12.5px;line-height:1.3}
.defs div{border:1px solid var(--line);border-radius:8px;padding:5px 8px}.defs b{display:block;font-size:12px;letter-spacing:.03em}
.bar{display:flex;justify-content:flex-end;margin-top:6px;color:var(--mut);font-size:14px}.prog{font-weight:700;color:var(--ink);font-size:18px}
main{max-width:1100px;margin:0 auto;padding:12px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
h2{margin:0 0 8px;font-size:15px;letter-spacing:.02em}h2 .n{display:inline-block;min-width:22px;color:var(--acc)}
.task{border:2px solid var(--acc)}.task .big{font-size:20px;font-weight:700;margin-bottom:6px}
.guide{margin:6px 0 0 0;padding-left:20px;font-size:14.5px}.guide li{margin:2px 0}
.chain{color:var(--mut);font-size:12.5px;margin-top:8px}
.note{color:var(--mut);font-size:13px;margin:0 0 8px}
.pre{white-space:pre-wrap;word-break:break-word}
.ann td{padding:3px 14px 3px 0;vertical-align:top}.ann td:first-child{color:var(--mut);white-space:nowrap}
.mono{font-family:Consolas,monospace;font-size:14px}
table.ver{width:100%;border-collapse:collapse}table.ver td{border-top:1px solid var(--line);padding:9px 8px;vertical-align:top}
table.ver tr.judged td{background:var(--hi)}
.fr{font-weight:700;white-space:nowrap}.flag{display:block;color:var(--warn);font-weight:700;font-size:13px;margin-top:4px}
.ans{font-weight:800;padding:1px 8px;border-radius:6px;border:1px solid currentColor}.ans.YES{color:var(--yes)}.ans.NO{color:var(--no)}
.claim{font-weight:600;margin-bottom:4px}.claim span{color:var(--mut);font-weight:400}
.why{font-size:15px}.lbl{color:var(--mut);font-size:12.5px}
.step{display:grid;grid-template-columns:30px 1fr;gap:8px;border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:8px 0}
.step .n{font-weight:800;font-size:18px;color:var(--acc)}.step b{display:block;font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
.verdict{display:flex;gap:14px;align-items:baseline;border-top:1px solid var(--line);padding-top:8px;margin-top:4px}
#aiv{font-size:20px;font-weight:800}#conf{color:var(--mut)}
#context{max-height:220px;overflow:auto;font-size:14px;resize:vertical;border:1px solid var(--line);border-radius:6px;padding:8px}
.btns{display:grid;grid-template-columns:1.3fr repeat(4,1fr);gap:10px}
button{font:inherit;font-weight:600;padding:12px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}button:disabled{opacity:.45;cursor:default}
button.sel{background:var(--sel);border-color:var(--acc)}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
kbd{font:12px Consolas,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;margin-right:6px;color:var(--mut)}
button.primary kbd{color:#fff;border-color:rgba(255,255,255,.6)}
textarea{width:100%;min-height:64px;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);margin-top:10px}
#err{display:none;background:#fde8e8;color:#8a1c1c;border:1px solid #e5a5a5;border-radius:8px;padding:8px 12px;margin:10px 0}
.hidden{display:none}
@media (max-width:800px){.defs{grid-template-columns:1fr 1fr}.btns{grid-template-columns:1fr 1fr}}
</style></head><body>
<header>
 <div class="defs">
  <div><b>ROUNDING_REJECTION</b>The question's figure matches the true value at the precision it is written to, and the model said NO because it is not exact (even if the model's own arithmetic is slightly off).</div>
  <div><b>GENERATOR_ERROR</b>The question itself is wrong (value beyond rounding, direction, base year or scope). Use the plain reading of the numbers over the dataset annotation.</div>
  <div><b>MODEL_ERROR</b>The question is correct, and the model rejects it for a reason other than rounding.</div>
  <div><b>UNCLEAR</b>Cannot decide, or two categories fit equally.</div>
 </div>
 <div class="bar"><span><span class="prog" id="prog"></span> done</span></div>
</header>
<main>
 <div id="err"></div>
 <div id="done" class="card hidden"><h2>All done</h2><div id="donetext"></div></div>
 <div id="work" class="hidden">

  <div class="card task" id="task">
   <div class="big">The model answered <span style="color:var(--no)">NO</span> to the <span id="judged"></span> version of this question. Why?</div>
   <ol class="guide">
    <li>Find what that version claimed (<b>section 2</b>, highlighted row).</li>
    <li>Is the claim correct? Compare it with the true value (<b>section 3</b>). If not &rarr; <b>GENERATOR_ERROR</b>.</li>
    <li>If it is correct: is the model's only complaint that it is "not exact"? Yes &rarr; <b>ROUNDING_REJECTION</b>; any other reason &rarr; <b>MODEL_ERROR</b>.</li>
    <li>Cannot tell &rarr; <b>UNCLEAR</b>.</li>
   </ol>
   <div class="chain">How the data was made: dataset question &rarr; the generator (gpt-oss-120b) rewrote it as 3 YES/NO versions (their exact wording was lost) &rarr; the answering model (name hidden) answered each version &rarr; Claude checked the NO &rarr; you verify Claude.</div>
  </div>

  <div class="card"><h2><span class="n">1</span>Original question (from the dataset, <span id="dataset"></span>)</h2>
   <table class="ann">
    <tr><td>Question</td><td id="annq"></td></tr>
    <tr><td>Dataset's answer</td><td id="anna"></td></tr>
    <tr><td>Dataset's calculation</td><td id="annf" class="mono"></td></tr>
   </table>
   <div class="note" id="annhelp" style="margin-top:6px"></div>
  </div>

  <div class="card"><h2><span class="n">2</span>The three versions and the model's answers</h2>
   <div class="note">Each version stated the same fact in a different form. The generator's exact wording was lost, so what the judged version claimed is recovered from the model's reasoning. The model saw only one version at a time, plus the context (section 4).</div>
   <table class="ver" id="answers"></table>
  </div>

  <div class="card"><h2><span class="n">3</span>Claude's check of the NO</h2>
   <div class="note">Step 2's arithmetic is computed by a script from the context. Steps 1, 3 and 4 are Claude's reading: these are what you are verifying.</div>
   <div id="steps"></div>
   <div class="verdict"><span class="lbl">Claude's verdict:</span><span id="aiv"></span><span id="conf"></span></div>
  </div>

  <div class="card"><h2><span class="n">4</span>Context the model saw (reference)</h2>
   <div id="context" class="pre"></div></div>

  <div class="card"><h2><span class="n">5</span>Your verdict</h2>
   <div class="btns" id="btns"></div>
   <textarea id="notes" placeholder="Notes (optional). Ctrl+Enter = next row"></textarea>
   <button class="primary" id="next" style="width:100%;margin-top:10px" disabled><kbd>Enter</kbd>Next</button>
  </div>
 </div>
</main>
<script>
const V=["ROUNDING_REJECTION","GENERATOR_ERROR","MODEL_ERROR","UNCLEAR"];
const STEP=["Step 1: what the judged version claimed","Step 2: the true value (from the context)","Step 3: claim vs true value","Step 4: what the model objected to"];
let S=null,busy=false,timer=null;
const $=id=>document.getElementById(id);
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e};
(function(){const b=$("btns");
  const mk=(choice,label,key)=>{const x=el("button");x.dataset.c=choice;x.append(el("kbd","",key),label);b.append(x)};
  mk("AGREE","Agree","A");V.forEach((v,i)=>mk(v,v,String(i+1)));})();
function err(m){const e=$("err");e.textContent=m||"";e.style.display=m?"block":"none"}
async function api(path,body){
  busy=true;
  try{
    const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json","X-Verify-Tool":"1"},body:body?JSON.stringify(body):undefined});
    const j=await r.json();
    if(!r.ok){err(j.error||"Error");if(j.state){S=j.state;render()}return}
    err("");S=j;render();
  }catch(e){err("Server not reachable: "+e)}finally{busy=false}
}
function render(){
  $("prog").textContent=S.progress.done+" / "+S.progress.total;
  if(S.stage==="done"){$("work").classList.add("hidden");$("done").classList.remove("hidden");
    $("donetext").textContent="All "+S.progress.total+" rows verified. You can close this tab.";return}
  $("done").classList.add("hidden");$("work").classList.remove("hidden");
  const r=S.row,newRow=window._tok!==S.token;
  $("judged").textContent=r.framing_plain;$("dataset").textContent=r.dataset;
  const an=r.annotation;$("annq").textContent=an.question;$("anna").textContent=an.answer;$("annf").textContent=an.formula;
  $("annhelp").textContent=(an.bench==="FinQA"?"Reading the program: steps run left to right; #0 = result of the 1st step, #1 = of the 2nd; const_100 = 100. ":
    an.bench==="TAT-QA"?"The derivation is the dataset's own formula. ":"")+"The generator built its versions from this answer (e.g. -0.18638 became 'fell 18.64%'). The dataset can itself be wrong.";
  const t=$("answers");t.innerHTML="";
  r.answers.forEach(a=>{const tr=el("tr",a.judged?"judged":"");
    const c1=el("td");c1.append(el("span","fr",a.framing));if(a.judged)c1.append(el("span","flag","<- the model said NO here"));
    const c2=el("td");c2.append(el("span","ans "+a.answer,a.answer));
    const c3=el("td");
    if(a.judged){const cl=el("div","claim");cl.append(el("span","","Claimed: "),r.claim);c3.append(cl)}
    c3.append(el("div","lbl","Model's reasoning:"),el("div","why pre",a.reasoning||"(no reasoning recorded)"));
    tr.append(c1,c2,c3);t.append(tr)});
  const st=$("steps");st.innerHTML="";
  r.steps.forEach((s,i)=>{const d=el("div","step");const body=el("div");body.append(el("b","",STEP[i]),el("div","pre",s));
    d.append(el("div","n",String(i+1)),body);st.append(d)});
  $("aiv").textContent=r.ai_verdict;$("conf").textContent="(confidence: "+r.confidence+", Claude's own rating)";
  if(newRow){$("context").textContent=r.context;$("context").scrollTop=0}
  const mine=S.stage==="picked"?S.my_verdict:null;
  $("btns").querySelectorAll("button").forEach(b=>b.classList.toggle("sel",
    mine!==null&&((b.dataset.c==="AGREE"&&S.agreed==="TRUE")||(b.dataset.c!=="AGREE"&&b.dataset.c===mine&&S.agreed!=="TRUE"))));
  $("next").disabled=S.stage!=="picked";
  if(newRow){$("notes").value=S.notes||"";window.scrollTo(0,0)}
  window._tok=S.token;
}
function pick(c){if(busy||!S||S.stage==="done")return;api("/api/pick",{token:S.token,choice:c})}
async function next(){if(busy||!S||S.stage!=="picked")return;clearTimeout(timer);await api("/api/next",{token:S.token,notes:$("notes").value})}
$("btns").addEventListener("click",e=>{const b=e.target.closest("button");if(b)pick(b.dataset.c)});
$("next").addEventListener("click",next);
$("notes").addEventListener("input",()=>{clearTimeout(timer);const tok=S&&S.token;
  timer=setTimeout(()=>{if(S&&S.stage==="picked"&&S.token===tok)fetch("/api/notes",{method:"POST",headers:{"Content-Type":"application/json","X-Verify-Tool":"1"},body:JSON.stringify({token:tok,notes:$("notes").value})})},500)});
document.addEventListener("keydown",e=>{
  if(!S||S.stage==="done"||e.repeat||e.altKey||e.metaKey)return;
  if(e.target.tagName==="TEXTAREA"){if(e.ctrlKey&&e.key==="Enter"){e.preventDefault();next()}return}
  if(e.ctrlKey)return;
  const i="1234".indexOf(e.key);
  if(i>=0){e.preventDefault();pick(V[i])}
  else if(e.key==="a"||e.key==="A"){e.preventDefault();pick("AGREE")}
  else if(e.key==="Enter"){e.preventDefault();next()}
});
window.scrollTo=window.scrollTo||function(){};
api("/api/state");
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    p = lambda *a: os.path.join(HERE, *a)
    ap.add_argument("--verification", default=p("ai_rater", "verification.csv"))
    ap.add_argument("--explained", default=p("ai_rater", "flip_ai_explained.csv"))
    ap.add_argument("--sheet1", default=p("flip_manual_sheet.csv"))
    ap.add_argument("--sheet2", default=p("flip_manual_sheet_twoNO.csv"))
    ap.add_argument("--backup-dir", default=p("backup"))
    ap.add_argument("--finqa", default=os.path.join(os.path.dirname(HERE), "data", "finqa", "finqa_train_raw.json"))
    ap.add_argument("--tatqa", default=os.path.join(os.path.dirname(HERE), "data", "tatqa", "tatqa_dataset_train.json"))
    ap.add_argument("--results", default=os.path.join(os.path.dirname(HERE), "final_run", "thesis_results.csv"))
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    Handler.tool = Tool(Store(a.verification, a.explained, a.sheet1, a.sheet2, a.backup_dir, a.finqa, a.tatqa,
                              a.results))
    server = None
    for port in range(a.port, a.port + 11):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"No free port in {a.port}-{a.port + 10}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Verify tool running at {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
