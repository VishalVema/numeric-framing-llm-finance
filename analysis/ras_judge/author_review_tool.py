"""
author_review_tool.py -- the author's review of judge-1 labels (preregistration.md §12).  NOT BLIND.  NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\author_review_tool.py

For each of the 10 review triplets (author_review_sample_v2.csv, prereg §14: 5 judged same-side, 5 different-side) it
shows the three explanations, judge 1's v2 label, and a plain-English explanation of that label (plain_reasons_v2.csv,
written by Claude Opus 5.5 before the review).  The retired first sample (plain_reasons.csv) is not used.  The v2 label definitions are available in a fold-out, verbatim from judge_prompt.txt.
Buttons: Agree / Disagree; an optional comment box (shown for Disagree).  The first click is final.
Saves on every click to author_review_judge.csv (atomic write; backup in analysis/backup at each launch); resumes at
the first row without a decision; progress x / 10; a summary page at the end.  Every page says NOT BLIND.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BACKUP = os.path.join(ROOT, "analysis", "backup")
OUT = os.path.join(HERE, "author_review_judge.csv")
COLS = ["order", "triplet_id", "judge1_label", "my_decision", "my_comment", "reviewed_at"]
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding=ENC)


class ToolError(Exception):
    def __init__(self, msg, code=409):
        super().__init__(msg)
        self.code = code


def definitions():
    p = open(os.path.join(HERE, "judge_prompt.txt"), encoding="utf-8").read()
    return p.split("Explanation A:")[0].strip() + "\n\nChoose exactly one label" + \
        p.split("Choose exactly one label")[1].split("Reply with JSON")[0].rstrip()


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
        raise ToolError("Cannot save: close author_review_judge.csv in Excel and click again.", 500)


class Tool:
    def __init__(self):
        s = rd(os.path.join(HERE, "author_review_sample_v2.csv"))
        s["o"] = s.order.astype(int)
        self.rows = s.sort_values("o").set_index("triplet_id")
        pr = rd(os.path.join(HERE, "plain_reasons_v2.csv")).set_index("triplet_id")
        if set(pr.index) != set(self.rows.index):
            sys.exit("plain_reasons.csv must cover exactly the 10 author-check triplets")
        self.reasons = pr
        if not os.path.exists(OUT):
            df = pd.DataFrame({"order": self.rows.o.astype(str), "triplet_id": self.rows.index,
                               "judge1_label": [pr.at[t, "judge1_label"] for t in self.rows.index]})
            for c in COLS[3:]:
                df[c] = ""
            write_atomic(df.reset_index(drop=True), OUT)
        os.makedirs(BACKUP, exist_ok=True)
        shutil.copy2(OUT, os.path.join(BACKUP, f"author_review_judge_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        self.df = rd(OUT)
        if list(self.df.columns) != COLS:
            sys.exit(f"{OUT}: unexpected columns {list(self.df.columns)}")
        self.defs = definitions()
        self.hold = None
        self.lock = threading.RLock()

    def save(self, pos, **cols):
        new = self.df.copy()
        for k, v in cols.items():
            new.at[pos, k] = v
        write_atomic(new, OUT)
        self.df = new

    def current(self):
        if self.hold is not None:
            return self.hold
        todo = self.df.index[self.df.my_decision == ""]
        return int(todo[0]) if len(todo) else None

    def state(self):
        with self.lock:
            done, total = int((self.df.my_decision != "").sum()), len(self.df)
            pos = self.current()
            if pos is None:
                rows = [{"order": r.order, "triplet_id": r.triplet_id, "label": r.judge1_label,
                         "decision": r.my_decision, "comment": r.my_comment} for r in self.df.itertuples()]
                return {"stage": "done", "progress": {"done": done, "total": total}, "defs": self.defs, "summary": rows,
                        "agreed": sum(x["decision"] == "AGREE" for x in rows)}
            r = self.df.loc[pos]
            t = self.rows.loc[r.triplet_id]
            out = {"stage": "pick" if r.my_decision == "" else "picked", "token": r.triplet_id, "defs": self.defs,
                   "progress": {"done": done, "total": total}, "texts": [t.text_A, t.text_B, t.text_C],
                   "label": r.judge1_label, "reason": self.reasons.at[r.triplet_id, "plain_reason"]}
            if r.my_decision:
                out.update(decision=r.my_decision, comment=r.my_comment)
            return out

    def _cur(self, token):
        pos = self.current()
        if pos is None:
            raise ToolError("Nothing left to review.")
        if token != self.df.at[pos, "triplet_id"]:
            raise ToolError("This page is out of date (another tab?). Reloaded.")
        return pos

    def pick(self, token, choice):
        with self.lock:
            if choice not in ("AGREE", "DISAGREE"):
                raise ToolError("Invalid choice.", 400)
            pos = self._cur(token)
            if self.df.at[pos, "my_decision"] != "":
                raise ToolError("Already decided: the first click is final.")
            self.save(pos, my_decision=choice, reviewed_at=datetime.now().isoformat(timespec="seconds"))
            self.hold = pos
            return self.state()

    def comment(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_decision"] == "":
                raise ToolError("Choose Agree or Disagree first.")
            self.save(pos, my_comment="\n".join(l.rstrip() for l in str(text).strip().splitlines()))
            return self.state()

    def next(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_decision"] == "":
                raise ToolError("Choose Agree or Disagree first.")
            if text is not None:
                self.comment(token, text)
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
        if self.headers.get("X-Author-Review") != "1":
            return self._send(403, json.dumps({"error": "forbidden"}))
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            t, tok = self.tool, body.get("token")
            if self.path == "/api/pick":
                st = t.pick(tok, body.get("choice"))
            elif self.path == "/api/comment":
                st = t.comment(tok, body.get("comment", ""))
            elif self.path == "/api/next":
                st = t.next(tok, body.get("comment"))
            else:
                return self._send(404, "{}")
            self._send(200, json.dumps(st))
        except ToolError as e:
            self._send(e.code, json.dumps({"error": str(e), "state": self.tool.state()}))
        except Exception as e:  # noqa: BLE001
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}", "state": self.tool.state()}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Review of judge labels (not blind)</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2230;--mut:#5b6577;--line:#d9dde5;--acc:#2456d6;--sel:#dbe6ff;--warn:#9a5b00}
@media (prefers-color-scheme:dark){:root{--bg:#14171d;--card:#1d222b;--ink:#e8ebf1;--mut:#9aa4b5;--line:#343b49;--acc:#6f9bff;--sel:#27386a;--warn:#f0a24a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto;padding:12px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
h2{margin:0 0 8px;font-size:15px}.bar{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.nb{color:var(--warn);font-weight:700}.prog{font-weight:700;font-size:18px}
.defs{white-space:pre-wrap;font-size:14px;line-height:1.45;margin-top:8px}
.ex{border-left:4px solid var(--line);padding:6px 10px;margin:10px 0;white-space:pre-wrap}.ex b{color:var(--acc)}
.lab{font-size:18px;font-weight:800}.why{margin-top:6px}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button{font:inherit;font-weight:600;padding:12px 6px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}button:disabled{opacity:.45;cursor:default}
button.sel{background:var(--sel);border-color:var(--acc);opacity:1}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
kbd{font:12px Consolas,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;margin-right:6px;color:var(--mut)}
button.primary kbd{color:#fff;border-color:rgba(255,255,255,.6)}
textarea{width:100%;min-height:70px;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);margin-top:10px}
#err{display:none;background:#fde8e8;color:#8a1c1c;border:1px solid #e5a5a5;border-radius:8px;padding:8px 12px;margin:10px 0}
.hidden{display:none}details summary{cursor:pointer;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid var(--line);padding:4px;text-align:left;vertical-align:top}
</style></head><body><main>
 <div class="card"><div class="bar"><h2>Review of the judge's labels &mdash; <span class="nb">NOT BLIND</span> (you see the judge's label)</h2>
  <span><span class="prog" id="prog"></span> reviewed</span></div>
  <details><summary>Label definitions (exactly as the judge saw them)</summary><div class="defs" id="defs"></div></details></div>
 <div id="err"></div>
 <div id="done" class="card hidden"><h2>All done (not blind)</h2><div id="donetext"></div><table id="sum"></table></div>
 <div id="work" class="hidden">
  <div class="card"><h2>The three explanations</h2><div id="texts"></div></div>
  <div class="card"><h2>The judge's label</h2><div class="lab" id="lab"></div><div class="why" id="why"></div>
   <div style="color:var(--mut);font-size:13px;margin-top:6px">Plain-English explanation written by Claude Opus 5.5 before your review.</div></div>
  <div class="card"><h2>Do you agree with the judge's label?</h2><div class="btns" id="btns"></div>
   <textarea id="comment" class="hidden" placeholder="Optional: why do you disagree? (Ctrl+Enter = next)"></textarea>
   <button class="primary" id="next" style="width:100%;margin-top:10px" disabled><kbd>Enter</kbd>Next</button>
   <div style="color:var(--mut);font-size:13px;margin-top:6px">Your first click is final.</div></div>
 </div>
</main><script>
const C=[["AGREE","Agree","1"],["DISAGREE","Disagree","2"]];
let S=null,busy=false,timer=null;const $=id=>document.getElementById(id);
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
(function(){const b=$("btns");C.forEach(([v,l,k])=>{const x=el("button");x.dataset.c=v;x.append(el("kbd","",k),l);b.append(x)})})();
function err(m){const e=$("err");e.textContent=m||"";e.style.display=m?"block":"none"}
async function api(path,body){busy=true;try{
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json","X-Author-Review":"1"},body:body?JSON.stringify(body):undefined});
  const j=await r.json();if(!r.ok){err(j.error||"Error");if(j.state){S=j.state;render()}return}err("");S=j;render();
 }catch(e){err("Server not reachable: "+e)}finally{busy=false}}
function render(){
  $("prog").textContent=S.progress.done+" / "+S.progress.total;$("defs").textContent=S.defs;
  if(S.stage==="done"){$("work").classList.add("hidden");$("done").classList.remove("hidden");
    $("donetext").textContent="You agreed with "+S.agreed+" of "+S.summary.length+" judge labels (a non-blind review). Saved in author_review_judge.csv.";
    const t=$("sum");t.innerHTML="";const h=el("tr");["#","triplet","judge label","your decision","your comment"].forEach(x=>h.append(el("th","",x)));t.append(h);
    S.summary.forEach(r=>{const tr=el("tr");[r.order,r.triplet_id,r.label,r.decision,r.comment].forEach(x=>tr.append(el("td","",String(x))));t.append(tr)});return}
  $("done").classList.add("hidden");$("work").classList.remove("hidden");
  const newRow=window._tok!==S.token;
  if(newRow){const t=$("texts");t.innerHTML="";["A","B","C"].forEach((k,i)=>{const d=el("div","ex");d.append(el("b","","Explanation "+k+": "),S.texts[i]);t.append(d)})}
  $("lab").textContent=S.label;$("why").textContent=S.reason;
  $("btns").querySelectorAll("button").forEach(b=>{b.classList.toggle("sel",S.stage==="picked"&&b.dataset.c===S.decision);b.disabled=S.stage==="picked"});
  $("comment").classList.toggle("hidden",!(S.stage==="picked"&&S.decision==="DISAGREE"));
  $("next").disabled=S.stage!=="picked";
  if(newRow){$("comment").value=S.comment||"";window.scrollTo(0,0)}window._tok=S.token;
}
function pick(c){if(busy||!S||S.stage!=="pick")return;api("/api/pick",{token:S.token,choice:c})}
async function next(){if(busy||!S||S.stage!=="picked")return;clearTimeout(timer);await api("/api/next",{token:S.token,comment:$("comment").value})}
$("btns").addEventListener("click",e=>{const b=e.target.closest("button");if(b)pick(b.dataset.c)});$("next").addEventListener("click",next);
$("comment").addEventListener("input",()=>{clearTimeout(timer);const tok=S&&S.token;timer=setTimeout(()=>{if(S&&S.stage==="picked"&&S.token===tok)fetch("/api/comment",{method:"POST",headers:{"Content-Type":"application/json","X-Author-Review":"1"},body:JSON.stringify({token:tok,comment:$("comment").value})})},500)});
document.addEventListener("keydown",e=>{if(!S||S.stage==="done"||e.repeat||e.altKey||e.metaKey)return;
  if(e.target.tagName==="TEXTAREA"){if(e.ctrlKey&&e.key==="Enter"){e.preventDefault();next()}return}if(e.ctrlKey)return;
  if(e.key==="1"){e.preventDefault();pick("AGREE")}else if(e.key==="2"){e.preventDefault();pick("DISAGREE")}else if(e.key==="Enter"){e.preventDefault();next()}});
api("/api/state");
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    Handler.tool = Tool()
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
    print(f"Author review tool (NOT BLIND) running at {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
