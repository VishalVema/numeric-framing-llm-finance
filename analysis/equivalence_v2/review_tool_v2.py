"""
review_tool_v2.py -- the author's review of the v2 equivalence classification.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\equivalence_v2\\review_tool_v2.py

Rows to review (pre-registration §3): every FLAG question + a random 15 of the script's EQUIVALENT / NON_EQUIVALENT
decisions (numpy default_rng(20261018), drawn from the decided ids sorted alphabetically).  The set is drawn ONCE on
first launch and saved (review_set.csv); later launches reuse it.  All rows are shown in one shuffled order so the
reviewer cannot tell FLAG rows from sampled rows.

Shown: the dataset question, the program / derivation, the dataset answer.  The script's decision is revealed only
after the reviewer has clicked; the old (AI) classification is never read or shown.  A verdict changed after the
reveal is kept, but the first click is stored in first_verdict and changed_after_reveal = TRUE.

Saves on every click to author_review.csv (atomic write; backup in analysis/backup at each launch).  Resumes at the
first row without a verdict.  Progress x / N at the top.

--check  (pre-registration §7): the author check of 10 final decisions (5 script + 5 Claude Opus 5.5), read from
author_check_set.csv and saved to author_check.csv.  The decision revealed after the click is the v2 label from
question_equivalence_v2.csv, with its source and reason.  Nothing is drawn in this mode.
"""
import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SEED = 20261018
N_RANDOM = 15
SCRIPT_OUT = os.path.join(HERE, "classify_v2_output.csv")
REVIEW = os.path.join(HERE, "author_review.csv")
REVIEW_SET = os.path.join(HERE, "review_set.csv")
CHECK = os.path.join(HERE, "author_check.csv")
CHECK_SET = os.path.join(HERE, "author_check_set.csv")
V2 = os.path.join(HERE, "question_equivalence_v2.csv")
BACKUP = os.path.join(ROOT, "analysis", "backup")
VERDICTS = ["EQUIVALENT", "NON_EQUIVALENT", "AMBIGUOUS"]
COLS = ["order", "question_id", "my_verdict", "first_verdict", "changed_after_reveal", "my_notes", "reviewed_at"]
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding=ENC)


class ToolError(Exception):
    def __init__(self, msg, code=409):
        super().__init__(msg)
        self.code = code


def draw_review_set(script):
    """FLAG rows + random 15 decided rows; shuffled order.  Written once."""
    flags = sorted(script[script.script_label == "FLAG"].question_id)
    decided = sorted(script[script.script_label.isin(["EQUIVALENT", "NON_EQUIVALENT"])].question_id)
    picked = sorted(np.random.default_rng(SEED).choice(decided, N_RANDOM, replace=False).tolist())
    ids = flags + picked
    random.Random(SEED).shuffle(ids)
    rs = pd.DataFrame({"order": range(1, len(ids) + 1), "question_id": ids,
                       "review_set": ["FLAG" if q in flags else "random15" for q in ids]})
    rs.to_csv(REVIEW_SET, index=False, encoding=ENC)
    rv = pd.DataFrame({"order": rs.order.astype(str), "question_id": rs.question_id})
    for c in COLS[2:]:
        rv[c] = ""
    write_atomic(rv, REVIEW)


def write_atomic(df, path):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "w", encoding=ENC, newline="") as fh:
            df.to_csv(fh, index=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except PermissionError:
        os.path.exists(tmp) and os.remove(tmp)
        raise ToolError("Cannot save: close author_review.csv in Excel and click again.", 500)


class Tool:
    def __init__(self, check=False):
        script = rd(SCRIPT_OUT)
        self.check = check
        self.path = CHECK if check else REVIEW
        if check:
            if not os.path.exists(CHECK):
                sys.exit("author_check.csv not found - it is created by make_author_check.py")
            v2 = rd(V2).set_index("question_id")
            self.reveal = lambda q: {"label": v2.at[q, "group"], "rule": "source: " + v2.at[q, "label_source"],
                                     "detail": v2.at[q, "reason"]}
        else:
            if not os.path.exists(REVIEW):
                draw_review_set(script)
            sc = script.set_index("question_id")
            self.reveal = lambda q: {"label": sc.at[q, "script_label"], "rule": sc.at[q, "rule"],
                                     "detail": sc.at[q, "detail"]}
        os.makedirs(BACKUP, exist_ok=True)
        name = os.path.splitext(os.path.basename(self.path))[0]
        shutil.copy2(self.path, os.path.join(BACKUP, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        self.df = rd(self.path)
        if list(self.df.columns) != COLS:
            sys.exit(f"{self.path}: unexpected columns {list(self.df.columns)}")
        self.script = script.set_index("question_id")
        self.hold = None
        self.lock = threading.RLock()

    def save(self, pos, **cols):
        new = self.df.copy()
        for k, v in cols.items():
            new.at[pos, k] = v
        write_atomic(new, self.path)
        self.df = new

    def current(self):
        if self.hold is not None:
            return self.hold
        todo = self.df.index[self.df.my_verdict == ""]
        return int(todo[0]) if len(todo) else None

    def state(self):
        with self.lock:
            done, total = int((self.df.my_verdict != "").sum()), len(self.df)
            pos = self.current()
            if pos is None:
                return {"stage": "done", "progress": {"done": done, "total": total}}
            r = self.df.loc[pos]
            s = self.script.loc[r.question_id]
            out = {"stage": "pick" if r.my_verdict == "" else "picked", "token": r.question_id,
                   "progress": {"done": done, "total": total},
                   "row": {"question": s.question, "calc": s.program_or_derivation, "answer": s.answer,
                           "dataset": "FinQA" if s.dataset == "finqa" else "TAT-QA", "qid": r.question_id}}
            if r.my_verdict:      # revealed only after the click
                out.update(my_verdict=r.my_verdict, notes=r.my_notes, script=self.reveal(r.question_id))
            return out

    def _cur(self, token):
        pos = self.current()
        if pos is None:
            raise ToolError("Nothing left to review.")
        if token != self.df.at[pos, "question_id"]:
            raise ToolError("This page is out of date (another tab?). Reloaded.")
        return pos

    def pick(self, token, choice):
        with self.lock:
            if choice not in VERDICTS:
                raise ToolError("Invalid choice.", 400)
            pos = self._cur(token)
            first = self.df.at[pos, "first_verdict"] or choice
            self.save(pos, my_verdict=choice, first_verdict=first,
                      changed_after_reveal="TRUE" if choice != first else "FALSE",
                      reviewed_at=datetime.now().isoformat(timespec="seconds"))
            self.hold = pos
            return self.state()

    def notes(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_verdict"] == "":
                raise ToolError("Choose a verdict first.")
            self.save(pos, my_notes="\n".join(l.rstrip() for l in str(text).strip().splitlines()))
            return self.state()

    def next(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_verdict"] == "":
                raise ToolError("Choose a verdict first.")
            if text is not None:
                self.notes(token, text)
            self.hold = None
            return self.state()


class Handler(BaseHTTPRequestHandler):
    tool = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8")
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
        if self.headers.get("X-Review-Tool") != "1":       # blocks cross-site form posts to localhost
            return self._send(403, json.dumps({"error": "forbidden"}))
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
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
        except ToolError as e:
            self._send(e.code, json.dumps({"error": str(e), "state": self.tool.state()}))
        except Exception as e:  # noqa: BLE001
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}", "state": self.tool.state()}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Equivalence review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2230;--mut:#5b6577;--line:#d9dde5;--acc:#2456d6;--sel:#dbe6ff}
@media (prefers-color-scheme:dark){:root{--bg:#14171d;--card:#1d222b;--ink:#e8ebf1;--mut:#9aa4b5;--line:#343b49;--acc:#6f9bff;--sel:#27386a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:8px 16px}
.defs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:13px;line-height:1.35}
.defs div{border:1px solid var(--line);border-radius:8px;padding:6px 9px}.defs b{display:block;font-size:12px;letter-spacing:.03em}
.bar{display:flex;justify-content:flex-end;margin-top:6px;color:var(--mut);font-size:14px}.prog{font-weight:700;color:var(--ink);font-size:18px}
main{max-width:980px;margin:0 auto;padding:12px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
h2{margin:0 0 8px;font-size:15px}
table.ann td{padding:5px 14px 5px 0;vertical-align:top}table.ann td:first-child{color:var(--mut);white-space:nowrap}
.q{font-size:19px;font-weight:600}.mono{font-family:Consolas,monospace;font-size:15px;word-break:break-word}
.help{color:var(--mut);font-size:13px;margin-top:6px}
.btns{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
button{font:inherit;font-weight:600;padding:12px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}button:disabled{opacity:.45;cursor:default}
button.sel{background:var(--sel);border-color:var(--acc)}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
kbd{font:12px Consolas,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;margin-right:6px;color:var(--mut)}
button.primary kbd{color:#fff;border-color:rgba(255,255,255,.6)}
textarea{width:100%;min-height:64px;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);margin-top:10px}
#reveal{border-left:4px solid var(--acc)}
#err{display:none;background:#fde8e8;color:#8a1c1c;border:1px solid #e5a5a5;border-radius:8px;padding:8px 12px;margin:10px 0}
.hidden{display:none}
@media (max-width:760px){.defs,.btns{grid-template-columns:1fr}}
</style></head><body>
<header>
 <div class="defs">
  <div><b>EQUIVALENT</b>The answer is a change between two values of the same thing (e.g. revenue 2018 vs 2019), so it can be said as an amount, a percentage or a multiplier.</div>
  <div><b>NON_EQUIVALENT</b>The answer is one value, a total, an average, or a share of a total, so it has no natural percentage/multiplier form.</div>
  <div><b>AMBIGUOUS</b>I can't tell.</div>
 </div>
 <div class="bar"><span><span class="prog" id="prog"></span> reviewed</span></div>
</header>
<main>
 <div id="err"></div>
 <div id="done" class="card hidden"><h2>All done</h2><div id="donetext"></div></div>
 <div id="work" class="hidden">
  <div class="card"><h2>Dataset question (<span id="ds"></span>)</h2>
   <table class="ann">
    <tr><td>Question</td><td class="q" id="q"></td></tr>
    <tr><td>Calculation</td><td class="mono" id="calc"></td></tr>
    <tr><td>Dataset's answer</td><td class="mono" id="ans"></td></tr>
   </table>
   <div class="help" id="help"></div>
  </div>
  <div class="card"><h2>Your verdict</h2>
   <div class="btns" id="btns"></div>
   <textarea id="notes" placeholder="Notes (optional). Ctrl+Enter = next question"></textarea>
   <button class="primary" id="next" style="width:100%;margin-top:10px" disabled><kbd>Enter</kbd>Next</button>
  </div>
  <div class="card hidden" id="reveal"><h2>The decision being checked (shown only after your click)</h2>
   <div id="script"></div>
   <div class="help">You can still change your verdict; your first click is kept separately.</div>
  </div>
 </div>
</main>
<script>
const V=["EQUIVALENT","NON_EQUIVALENT","AMBIGUOUS"];
let S=null,busy=false,timer=null;
const $=id=>document.getElementById(id);
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
(function(){const b=$("btns");V.forEach((v,i)=>{const x=el("button");x.dataset.c=v;x.append(el("kbd","",String(i+1)),v);b.append(x)})})();
function err(m){const e=$("err");e.textContent=m||"";e.style.display=m?"block":"none"}
async function api(path,body){busy=true;try{
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json","X-Review-Tool":"1"},body:body?JSON.stringify(body):undefined});
  const j=await r.json();if(!r.ok){err(j.error||"Error");if(j.state){S=j.state;render()}return}err("");S=j;render();
 }catch(e){err("Server not reachable: "+e)}finally{busy=false}}
function render(){
  $("prog").textContent=S.progress.done+" / "+S.progress.total;
  if(S.stage==="done"){$("work").classList.add("hidden");$("done").classList.remove("hidden");
    $("donetext").textContent="All "+S.progress.total+" questions reviewed. You can close this tab.";return}
  $("done").classList.add("hidden");$("work").classList.remove("hidden");
  const r=S.row,newRow=window._tok!==S.token;
  $("ds").textContent=r.dataset;$("q").textContent=r.question;$("calc").textContent=r.calc||"(no calculation given)";$("ans").textContent=r.answer;
  $("help").textContent=r.dataset==="FinQA"?"FinQA program: steps run left to right; #0 = result of the 1st step, #1 = of the 2nd; const_100 = 100.":"TAT-QA derivation: the dataset's own formula.";
  $("btns").querySelectorAll("button").forEach(b=>b.classList.toggle("sel",S.stage==="picked"&&b.dataset.c===S.my_verdict));
  $("next").disabled=S.stage!=="picked";
  const rv=$("reveal");
  if(S.stage==="picked"&&S.script){rv.classList.remove("hidden");$("script").textContent=S.script.label+"  (rule "+S.script.rule+")  "+S.script.detail}
  else rv.classList.add("hidden");
  if(newRow){$("notes").value=S.notes||"";window.scrollTo(0,0)}
  window._tok=S.token;
}
function pick(c){if(busy||!S||S.stage==="done")return;api("/api/pick",{token:S.token,choice:c})}
async function next(){if(busy||!S||S.stage!=="picked")return;clearTimeout(timer);await api("/api/next",{token:S.token,notes:$("notes").value})}
$("btns").addEventListener("click",e=>{const b=e.target.closest("button");if(b)pick(b.dataset.c)});
$("next").addEventListener("click",next);
$("notes").addEventListener("input",()=>{clearTimeout(timer);const tok=S&&S.token;
  timer=setTimeout(()=>{if(S&&S.stage==="picked"&&S.token===tok)fetch("/api/notes",{method:"POST",headers:{"Content-Type":"application/json","X-Review-Tool":"1"},body:JSON.stringify({token:tok,notes:$("notes").value})})},500)});
document.addEventListener("keydown",e=>{
  if(!S||S.stage==="done"||e.repeat||e.altKey||e.metaKey)return;
  if(e.target.tagName==="TEXTAREA"){if(e.ctrlKey&&e.key==="Enter"){e.preventDefault();next()}return}
  if(e.ctrlKey)return;
  const i="123".indexOf(e.key);
  if(i>=0){e.preventDefault();pick(V[i])}else if(e.key==="Enter"){e.preventDefault();next()}
});
api("/api/state");
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true", help="the 10-row author check (pre-registration §7)")
    a = ap.parse_args()
    Handler.tool = Tool(check=a.check)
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
    print(f"Review tool running at {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
