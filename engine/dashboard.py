"""A self-contained local HTML view of paired trajectories."""

import csv
import json
from html import escape

TASK_HEADERS = {
    "catechol": ("Catechol | GGOLLuM", "Catechol"),
    "hplc": ("HPLC | GGOLLuM", "HPLC"),
    "suzuki": ("Suzuki-Miyaura | GGOLLuM", "Suzuki-Miyaura"),
    "svm": ("SVM | GGOLLuM", "HPO-B / SVM"),
    "xgboost": ("XGBoost | GGOLLuM", "HPO-B / XGBoost"),
    "peptide": ("Peptide-AMP | GGOLLuM", "Peptide-AMP 抗菌肽设计"),
    "drd2": ("SMILES-DRD2 | GGOLLuM", "SMILES-DRD2 分子设计"),
}

PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
body{background:#f5f6f7;color:#182e3b;font:15px/1.55 "Microsoft YaHei",sans-serif;margin:auto;padding:26px 4%;max-width:1190px}
header,.line{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
h1{font-size:27px;letter-spacing:-.7px;margin:0}h2{font-size:17px;margin:0 0 12px}p{color:#536777;margin:8px 0}
select{padding:7px 15px;border:1px solid #adc1c7;border-radius:6px;background:white;color:inherit}
#warning{font-weight:bold;color:#9b4b00;background:#fff0d3;padding:10px 16px;border-radius:6px}
section{background:white;border-radius:10px;border:1px solid #dde5ea;margin:16px 0;padding:18px;overflow:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}
.grid section{margin:0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid #eff1f3;padding:10px 9px}
td:first-child,th:first-child{text-align:left}th{color:#506472;font-size:13px}
svg{width:100%;display:block;overflow:visible;touch-action:pan-y}
small{font-size:13px}b{font-weight:600}.legend{font-size:14px}
@media print{body{padding:0;background:white}.grid{grid-template-columns:1fr 1fr}section{break-inside:avoid}}
</style></head><body>
<header><h1>__HEADING__</h1><label>配对种子　<select id="seed"></select></label></header>
<p>__MODEL__　·　__ROUNDS__ 轮　·　每轮 __POOL__ 个候选，送评 1 个　·　各项越高越好</p>
__WARNING__
<section><div class="line"><h2>全部实验 · 四项指标</h2><span>比较　<select id="left"></select>　与　<select id="right"></select></span><div id="legend" class="legend"></div></div>
<table><thead><tr><th>方法</th><th>BSF</th><th>Mean</th><th>Top-10</th><th>Pool Mean</th></tr></thead><tbody id="stats"></tbody></table>
<p><small>差值按改进减复现计算。多种子汇总显示均值 ± 样本标准差，差值按种子配对后汇总。未满十轮时 Top-10 留空。</small></p></section>
<div class="grid" id="plots"></div>
<script>
const labels=__LABELS__,runs=__DATA__,keys=['BSF','Mean','Top10','pool_this_round'],titles=['迄今最优 · BSF','送评均值 · Mean','前十均值 · Top-10','每轮候选池均值 · Pool Mean'],colors=['#2265a4','#00856e'];
const $=id=>document.getElementById(id),fmt=x=>x==null?'—':x.toFixed(4),avg=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:null;
$('seed').add(new Option('全部种子','all'));
for(const s of runs)$('seed').add(new Option('Seed '+s.seed,s.seed));
for(const [i,name] of labels.entries()){for(const id of ['left','right'])$(id).add(new Option(name,i))}
const e3=labels.findIndex(v=>v==='E3'||v.startsWith('E3 '));$('left').value='0';$('right').value=String(e3>0?e3:Math.min(1,labels.length-1));
function render(){
const idx=[+$('left').value,+$('right').value];
const names=idx.map(i=>labels[i]);
$('legend').innerHTML=colors.map((c,i)=>'<b style="color:'+c+'">━ '+names[i]+'</b>').join('　　 ');
const r=runs.filter(s=>$('seed').value=='all'||s.seed==$('seed').value), n=r[0].curves[0].length;
const value=(s,i,k)=>s.curves[i][n-1][k===3?4:k];
$('stats').innerHTML=[...labels,names[1].split(' ')[0]+' − '+names[0].split(' ')[0]].map((name,i)=>'<tr><td>'+name+'</td>'+keys.map((_,k)=>{
const a=r.map(s=>i===labels.length?(value(s,idx[0],k)==null?null:value(s,idx[1],k)-value(s,idx[0],k)):value(s,i,k)).filter(v=>v!=null);
const m=avg(a),sd=a.length>1?Math.sqrt(a.reduce((t,v)=>t+(v-m)**2,0)/(a.length-1)):null;
return '<td>'+fmt(m)+(sd==null?'':' ± '+fmt(sd))+'</td>'}).join('')+'</tr>').join('');
$('plots').replaceChildren();
keys.forEach((key,k)=>{
const a=colors.map((c,i)=>Array.from({length:n},(_,j)=>avg(r.map(s=>s.curves[idx[i]][j][k]).filter(v=>v!=null))));
const vals=a.flat().filter(v=>v!=null),box=document.createElement('section');$('plots').append(box);
box.innerHTML='<h2>'+titles[k]+'</h2>';if(!vals.length){box.innerHTML+='<p>送评次数不足十次</p>';return}
let lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max((hi-lo)*.09,.001);lo-=pad;hi+=pad;
const x=j=>60+414*j/Math.max(n-1,1),y=v=>183-165*(v-lo)/(hi-lo);
let g='<svg viewBox="0 0 490 215" role="img">';
for(let t=0;t<5;t++){let v=lo+(hi-lo)*t/4;g+='<path stroke="#e3eaee" d="M60 '+y(v)+'H475"/><text x="50" y="'+(y(v)+4)+'" text-anchor="end" font-size="12" fill="#536777">'+v.toFixed(3)+'</text>'}
for(let j of new Set([0,Math.floor((n-1)/2),n-1]))g+='<text x="'+x(j)+'" y="205" text-anchor="middle" font-size="12" fill="#536777">'+(j+1)+'</text>';
a.forEach((series,i)=>{g+='<polyline fill="none" stroke-width="2.4" stroke="'+colors[i]+'" points="'+series.map((v,j)=>v==null?'':x(j)+','+y(v)).join(' ')+'"/><circle cx="'+x(n-1)+'" cy="'+y(series[n-1])+'" r="3" fill="'+colors[i]+'"/>'});
box.innerHTML+=g+'<line y1="15" y2="185" stroke="#8da5aa" stroke-dasharray="4 3"/></svg><small></small>';
let svg=box.querySelector('svg'),line=box.querySelector('line');
function inspect(j){line.setAttribute('x1',x(j));line.setAttribute('x2',x(j));box.querySelector('small').textContent='第 '+(j+1)+' 轮　'+names[0]+' '+fmt(a[0][j])+'　'+names[1]+' '+fmt(a[1][j])}
svg.onpointermove=e=>{let rect=svg.getBoundingClientRect();inspect(Math.max(0,Math.min(n-1,Math.round(((e.clientX-rect.left)*490/rect.width-60)*(n-1)/414))))};inspect(n-1);
})}
for(const id of ['seed','left','right'])$(id).onchange=render;render();
</script></body></html>"""


def dashboard(root, plan, methods, labels):
    data = []
    for seed in plan["seeds"]:
        curves = []
        for name in methods:
            with (root / name / f"seed_{seed:03d}" / "trajectory.csv").open(encoding="utf-8-sig") as f:
                curves.append(
                    [
                        [
                            float(row[k]) if row[k] else None
                            for k in ("BSF", "Mean", "Top10", "pool_this_round", "PoolMean")
                        ]
                        for row in csv.DictReader(f)
                    ]
                )
        data.append(dict(seed=seed, curves=curves))
    title, heading = TASK_HEADERS.get(plan.get("task", ""), ("GGOLLuM", "GGOLLuM 优化实验"))
    warning = (
        '<p id="warning">随机小模型离线自检，Planner 为模拟器。仅验证代码流程。</p>'
        if plan.get("tiny")
        else ""
    )
    html = (
        PAGE.replace("__TITLE__", escape(title))
        .replace("__HEADING__", escape(heading))
        .replace("__LABELS__", json.dumps([escape(label) for label in labels], ensure_ascii=True))
        .replace("__DATA__", json.dumps(data, allow_nan=False))
        .replace("__MODEL__", escape(str(plan.get("model", plan["task"]))))
        .replace("__ROUNDS__", str(plan["rounds"]))
        .replace("__POOL__", str(plan["pool"]))
        .replace("__WARNING__", warning)
    )
    (root / "comparison.html").write_text(html, encoding="utf-8")
