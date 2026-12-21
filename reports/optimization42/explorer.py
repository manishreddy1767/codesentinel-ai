"""Generate a local aggregate-only validation explorer."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parent
groups=list(csv.DictReader((root/'groups.csv').open(encoding='utf8')))
for row in groups:
    if row['axis']=='flow':
        row['group']={'1-1':'0','2-11':'1–10','12-51':'11–50','52+':'51+'}[row['group']]
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid R-GCN · Validation errors</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#163044;font:16px/1.55 system-ui}
main{max-width:1110px;margin:40px auto;padding:0 18px}small{font-weight:700;letter-spacing:.12em;color:#0b6b67}
h1{font-size:clamp(25px,5vw,42px);margin:8px 0;line-height:1.2}section,article{background:white;padding:18px;\
border:1px solid #dce4e9;border-radius:12px}
#cards,nav{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}article{flex:1;min-width:132px}
strong{display:block;font-size:28px}select{display:block;background:white;color:inherit;font:inherit;padding:7px;\
border-radius:5px;border:1px solid #97aeba}
label{font-size:14px;font-weight:600}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;border-bottom:1px solid #e0e8ed;padding:11px 9px}
td:first-child,th:first-child{text-align:left}td:nth-child(4){color:#933b14}td:nth-child(5){color:#714091}
th{color:#516579;font-size:13px}p{max-width:90ch}section{overflow:auto}.bar{min-width:110px}
footer{font-size:14px;color:#516579;margin-top:18px}</style>
<main><small>PRIMEVUL · VALIDATION ONLY · SEED 42</small>
<h1>Where Hybrid R-GCN misses</h1>
<p>Explore 14,876 functions across 41 projects. The cards cover the full validation cohort. Rows show how errors \
vary within each group.</p>
<nav>
<label>Decision policy<select id="policy"><option value="decision">Pooled 5% FPR target</option><option \
value="robust">Nested conservative 5% target</option></select></label>
<label>Group by<select id="axis"></select></label>
<label>Sort by<select id="sort"><option value="fn">Missed positives</option><option value="fp">False \
alarms</option><option value="n">Functions</option><option value="recall">Recall</option><option value="fpr">False \
positive rate</option></select></label></nav>
<div id="cards"></div>
<section><table><thead><tr><th>Group</th><th>Functions</th><\
th>TP</th><th>FN</th><th>FP</th><th>TN</th><th>Recall</th><th>FPR</th></tr></thead><tbody \
id="rows"></tbody></table></section>
<footer><p>Rates use positives for recall and negatives for FPR. A dash means the denominator is zero. The pooled \
cutoff was chosen on this cohort. The nested policy uses held-out project thresholds. The model checkpoint was \
previously selected on validation.</p>
<p>Graph size counts nodes before pruning. Flow counts retained DEF_USE edges. Structural groups overlap across \
views. The CWE field on negative examples supplies dataset context only. A false alarm does not establish a \
vulnerability.</p></footer>
</main><script>
const data=DATASET;
const el=id=>document.getElementById(id);
const labels={project:'Project',cwe:'CWE metadata',length:'Source lines',graph:'Original graph size',loss:'Input \
loss',flow:'Flow edges',truncated:'Token truncation',pruned:'Graph pruning',indexed:'Array indexing',\
pointer:'Pointer syntax',many_calls:'At least five calls',many_branches:'At least five if statements',loop:'Loop',\
memory_call:'Memory API marker',macro:'Preprocessor syntax',switch:'Switch',goto:'Goto'};
for(const [k,v] of Object.entries(labels))el('axis').add(new Option(v,k));
const percent=x=>x===''?'—':(100*x).toFixed(2)+'%';
function render(){
 const d=data.filter(r=>r.policy===el('policy').value),all=d.find(r=>r.axis==='all'),sort=el('sort').value;
 el('cards').replaceChildren();el('rows').replaceChildren();
 for(const [k,title] of [['fn','Misses'],['fp','False alarms'],['recall','Recall'],['fpr','FPR']]){
  let card=document.createElement('article'),strong=document.createElement('strong');
  card.textContent=title;strong.textContent=k==='fn'||k==='fp'?all[k]:percent(all[k]);card.append(strong);\
el('cards').append(card)}
 for(const row of d.filter(r=>r.axis===el('axis').value).sort((a,b)=>(b[sort]||-1)-(a[sort]||-1))){
  let tr=el('rows').insertRow();
  for(const k of ['group','n','tp','fn','fp','tn','recall','fpr']){
   let td=tr.insertCell();td.textContent=row[k];
   if(k==='recall'||k==='fpr'){
    td.className='bar';td.textContent=percent(row[k]);
    const color=k==='recall'?'#c7ede4':'#f9dfcc';
    td.style.background='linear-gradient(to right,'+color+' '+(row[k]*100)+'%,transparent 0%)'}
  }
 }
}
document.querySelectorAll('select').forEach(s=>s.onchange=render);render()
</script></html>"""
(root/'explorer.html').write_text(html.replace('DATASET',json.dumps(groups).replace('<',r'\u003c')),encoding='utf8')
