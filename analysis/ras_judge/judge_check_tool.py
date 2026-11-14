"""
judge_check_tool.py -- the author's blind check of the RAS judge (preregistration.md §5, §9).   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\ras_judge\\judge_check_tool.py

Shows the 10 author-check triplets (sample.csv, author_check_order 1-10) one at a time:
  - the label definitions EXACTLY as the v2 judge saw them, cut from judge_prompt.txt (everything except the three
    explanations and the JSON instruction), including the paragraph that form-specific arithmetic counts as
    SAME_LOGIC_DIFF_NUMBERS;
  - the three reasoning texts only, in the same A/B/C order the judge saw (no question, answers, model, RAS or group).
No judge label or reason is shown while labelling (author's change, preregistration.md §11).  The FIRST click is final:
a labelled row cannot be changed.  Only after all 10 rows are labelled does the tool show a summary page with the
author's label and the judge's v2 label (and reason) for each row.  Saves on every click to author_check.csv (atomic
write, backup in analysis/backup at each launch), resumes at the first row without a label, shows progress x / 10.
Refuses to start until every check triplet has a v2 judge label in judge_calls.jsonl.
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
CHECK = os.path.join(HERE, "author_check.csv")
LABELS = ["SAME", "SAME_LOGIC_DIFF_NUMBERS", "PARTLY_DIFFERENT", "DIFFERENT"]
COLS = ["order", "triplet_id", "my_label", "first_label", "changed_after_reveal", "my_notes", "reviewed_at"]
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding=ENC)


class ToolError(Exception):
    def __init__(self, msg, code=409):
        super().__init__(msg)
        self.code = code


def definitions():
    """The v2 prompt minus the three explanations and the JSON instruction, verbatim."""
    p = open(os.path.join(HERE, "judge_prompt.txt"), encoding="utf-8").read()
    intro = p.split("Explanation A:")[0].strip()
    labels = p.split("Choose exactly one label")[1].split("Reply with JSON")[0]
    return intro + "\n\nChoose exactly one label" + labels.rstrip()


def judge_labels(path):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("parsed"):
                    out[d["triplet_id"]] = d["parsed"]
    return out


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
        raise ToolError("Cannot save: close author_check.csv in Excel and click again.", 500)


class Tool:
    def __init__(self):
        s = rd(os.path.join(HERE, "sample.csv"))
        s = s[s.author_check_order != ""].copy()
        s["o"] = s.author_check_order.astype(int)
        self.rows = s.sort_values("o").set_index("triplet_id")
        self.judge = judge_labels(os.path.join(HERE, "judge_calls.jsonl"))
        missing = [t for t in self.rows.index if t not in self.judge]
        if missing:
            sys.exit(f"no v2 judge label yet for {missing} - run the full stage first")
        if not os.path.exists(CHECK):
            df = pd.DataFrame({"order": self.rows.o.astype(str), "triplet_id": self.rows.index})
            for c in COLS[2:]:
                df[c] = ""
            write_atomic(df.reset_index(drop=True), CHECK)
        os.makedirs(BACKUP, exist_ok=True)
        shutil.copy2(CHECK, os.path.join(BACKUP, f"ras_author_check_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        self.df = rd(CHECK)
        if list(self.df.columns) != COLS:
            sys.exit(f"{CHECK}: unexpected columns {list(self.df.columns)}")
        self.defs = definitions()
        self.hold = None
        self.lock = threading.RLock()

    def save(self, pos, **cols):
        new = self.df.copy()
        for k, v in cols.items():
            new.at[pos, k] = v
        write_atomic(new, CHECK)
        self.df = new

    def current(self):
        if self.hold is not None:
            return self.hold
        todo = self.df.index[self.df.my_label == ""]
        return int(todo[0]) if len(todo) else None

    def state(self):
        with self.lock:
            done, total = int((self.df.my_label != "").sum()), len(self.df)
            pos = self.current()
            if pos is None:            # all labelled: only now are the judge's labels shown
                rows = []
                for r in self.df.itertuples():
                    j = self.judge[r.triplet_id]
                    rows.append({"order": r.order, "triplet_id": r.triplet_id, "mine": r.my_label, "judge": j["label"],
                                 "reason": j["reason"], "agree": r.my_label == j["label"]})
                return {"stage": "done", "progress": {"done": done, "total": total}, "defs": self.defs,
                        "summary": rows, "agreed": sum(x["agree"] for x in rows)}
            r = self.df.loc[pos]
            t = self.rows.loc[r.triplet_id]
            out = {"stage": "pick" if r.my_label == "" else "picked", "token": r.triplet_id, "defs": self.defs,
                   "progress": {"done": done, "total": total},
                   "texts": [t.text_A, t.text_B, t.text_C]}
            if r.my_label:
                out.update(my_label=r.my_label, notes=r.my_notes)
            return out

    def _cur(self, token):
        pos = self.current()
        if pos is None:
            raise ToolError("Nothing left to check.")
        if token != self.df.at[pos, "triplet_id"]:
            raise ToolError("This page is out of date (another tab?). Reloaded.")
        return pos

    def pick(self, token, choice):
        with self.lock:
            if choice not in LABELS:
                raise ToolError("Invalid choice.", 400)
            pos = self._cur(token)
            if self.df.at[pos, "my_label"] != "":
                raise ToolError("Already labelled: the first click is final.")
            self.save(pos, my_label=choice, first_label=choice, changed_after_reveal="FALSE",
                      reviewed_at=datetime.now().isoformat(timespec="seconds"))
            self.hold = pos
            return self.state()

    def notes(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_label"] == "":
                raise ToolError("Choose a label first.")
            self.save(pos, my_notes="\n".join(l.rstrip() for l in str(text).strip().splitlines()))
            return self.state()

    def next(self, token, text):
        with self.lock:
            pos = self._cur(token)
            if self.df.at[pos, "my_label"] == "":
                raise ToolError("Choose a label first.")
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
        if self.headers.get("X-Judge-Check") != "1":      # blocks cross-site form posts to localhost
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
<html lang="en"><head><meta charset="utf-8"><title>Judge check</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2230;--mut:#5b6577;--line:#d9dde5;--acc:#2456d6;--sel:#dbe6ff}
@media (prefers-color-scheme:dark){:root{--bg:#14171d;--card:#1d222b;--ink:#e8ebf1;--mut:#9aa4b5;--line:#343b49;--acc:#6f9bff;--sel:#27386a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto;padding:12px 16px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
h2{margin:0 0 8px;font-size:15px}.bar{display:flex;justify-content:space-between;align-items:baseline}
.prog{font-weight:700;font-size:18px}.defs{white-space:pre-wrap;font-size:14px;line-height:1.45}
.ex{border-left:4px solid var(--line);padding:6px 10px;margin:10px 0;white-space:pre-wrap}.ex b{color:var(--acc)}
.btns{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
button{font:inherit;font-weight:600;padding:12px 6px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer;font-size:14px}
button:hover:not(:disabled){border-color:var(--acc)}button:disabled{opacity:.45;cursor:default}
button.sel{background:var(--sel);border-color:var(--acc)}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
kbd{font:12px Consolas,monospace;border:1px solid var(--line);border-radius:4px;padding:0 5px;margin-right:6px;color:var(--mut)}
button.primary kbd{color:#fff;border-color:rgba(255,255,255,.6)}
textarea{width:100%;min-height:60px;font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);margin-top:10px}
#reveal{border-left:4px solid var(--acc)}#err{display:none;background:#fde8e8;color:#8a1c1c;border:1px solid #e5a5a5;border-radius:8px;padding:8px 12px;margin:10px 0}
.hidden{display:none}details summary{cursor:pointer;font-weight:600}
@media (max-width:760px){.btns{grid-template-columns:1fr 1fr}}
</style></head><body><main>
 <div class="card"><div class="bar"><h2>Label definitions (exactly as the judge saw them)</h2><span><span class="prog" id="prog"></span> checked</span></div>
  <div class="defs" id="defs"></div></div>
 <div id="err"></div>
 <div id="done" class="card hidden"><h2>All done: your labels and the judge's</h2><div id="donetext"></div>
  <table id="sum" style="width:100%;border-collapse:collapse;margin-top:8px;font-size:14px"></table></div>
 <div id="work" class="hidden">
  <div class="card"><h2>The three explanations</h2><div id="texts"></div></div>
  <div class="card"><h2>Your label</h2><div class="btns" id="btns"></div>
   <textarea id="notes" placeholder="Notes (optional). Ctrl+Enter = next"></textarea>
   <button class="primary" id="next" style="width:100%;margin-top:10px" disabled><kbd>Enter</kbd>Next</button></div>
  <div style="color:var(--mut);font-size:13px">Your first click is final. The judge's labels are shown only after all 10 rows are labelled.</div>
 </div>
</main><script>
const L=["SAME","SAME_LOGIC_DIFF_NUMBERS","PARTLY_DIFFERENT","DIFFERENT"];
let S=null,busy=false,timer=null;const $=id=>document.getElementById(id);
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
(function(){const b=$("btns");L.forEach((v,i)=>{const x=el("button");x.dataset.c=v;x.append(el("kbd","",String(i+1)),v);b.append(x)})})();
function err(m){const e=$("err");e.textContent=m||"";e.style.display=m?"block":"none"}
async function api(path,body){busy=true;try{
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json","X-Judge-Check":"1"},body:body?JSON.stringify(body):undefined});
  const j=await r.json();if(!r.ok){err(j.error||"Error");if(j.state){S=j.state;render()}return}err("");S=j;render();
 }catch(e){err("Server not reachable: "+e)}finally{busy=false}}
function render(){
  $("prog").textContent=S.progress.done+" / "+S.progress.total;$("defs").textContent=S.defs;
  if(S.stage==="done"){$("work").classList.add("hidden");$("done").classList.remove("hidden");
    $("donetext").textContent="Agreement on the exact label: "+S.agreed+" / "+S.summary.length+". Saved in author_check.csv. You can close this tab.";
    const t=$("sum");t.innerHTML="";const h=el("tr");["#","triplet","your label","judge (v2)","match","judge's reason"].forEach(x=>{const c=el("th","",x);c.style.textAlign="left";c.style.borderBottom="1px solid var(--line)";c.style.padding="4px";h.append(c)});t.append(h);
    S.summary.forEach(r=>{const tr=el("tr");[r.order,r.triplet_id,r.mine,r.judge,r.agree?"yes":"no",r.reason].forEach(x=>{const c=el("td","",String(x));c.style.borderBottom="1px solid var(--line)";c.style.padding="4px";c.style.verticalAlign="top";tr.append(c)});t.append(tr)});return}
  $("done").classList.add("hidden");$("work").classList.remove("hidden");
  const newRow=window._tok!==S.token;
  if(newRow){const t=$("texts");t.innerHTML="";["A","B","C"].forEach((k,i)=>{const d=el("div","ex");d.append(el("b","","Explanation "+k+": "),S.texts[i]);t.append(d)})}
  $("btns").querySelectorAll("button").forEach(b=>{b.classList.toggle("sel",S.stage==="picked"&&b.dataset.c===S.my_label);b.disabled=S.stage==="picked"});
  $("next").disabled=S.stage!=="picked";
  if(newRow){$("notes").value=S.notes||"";window.scrollTo(0,0)}window._tok=S.token;
}
function pick(c){if(busy||!S||S.stage!=="pick")return;api("/api/pick",{token:S.token,choice:c})}
async function next(){if(busy||!S||S.stage!=="picked")return;clearTimeout(timer);await api("/api/next",{token:S.token,notes:$("notes").value})}
$("btns").addEventListener("click",e=>{const b=e.target.closest("button");if(b)pick(b.dataset.c)});$("next").addEventListener("click",next);
$("notes").addEventListener("input",()=>{clearTimeout(timer);const tok=S&&S.token;timer=setTimeout(()=>{if(S&&S.stage==="picked"&&S.token===tok)fetch("/api/notes",{method:"POST",headers:{"Content-Type":"application/json","X-Judge-Check":"1"},body:JSON.stringify({token:tok,notes:$("notes").value})})},500)});
document.addEventListener("keydown",e=>{if(!S||S.stage==="done"||e.repeat||e.altKey||e.metaKey)return;
  if(e.target.tagName==="TEXTAREA"){if(e.ctrlKey&&e.key==="Enter"){e.preventDefault();next()}return}if(e.ctrlKey)return;
  const i="1234".indexOf(e.key);if(i>=0){e.preventDefault();pick(L[i])}else if(e.key==="Enter"){e.preventDefault();next()}});
api("/api/state");
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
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
    print(f"Judge check tool running at {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
