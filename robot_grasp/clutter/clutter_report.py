"""Offline scan-by-scan replay of clutter planning decisions."""
from robot_grasp.paths import REPORTS
import json
from robot_grasp.vision.rgbd import project


def render(rows, frames):
    for row in rows:
        for scan in row["scans"]:
            for p in scan["objects"]:
                p["uv"]=project(p["x"],p["y"],p["top"])
    page="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Panda · 多物体分拣</title>
<style>
body{margin:32px auto;padding:0 4%;max-width:1020px;background:#101b26;color:#eaf4fa;font:16px/1.65 system-ui;font-variant-numeric:tabular-nums}
b{color:#6fe5c3}h1{margin:4px 0;font-size:clamp(25px,4vw,38px)}p,small{color:#b5c9d8}nav,main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
article,figure{background:#1b2b3b;padding:16px;border-radius:10px;margin:0}strong{display:block;font-size:25px}main{grid-template-columns:1fr 1fr}
button,select{background:#213849;color:inherit;border:1px solid #577188;border-radius:7px;padding:7px 12px;font:inherit;cursor:pointer}
button.on{border-color:#6fe5c3;color:#6fe5c3}svg{width:100%;display:block;margin-top:10px}section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:10px 7px;text-align:right;border-bottom:1px solid #40566a}th:first-child,td:first-child{text-align:left}
code{color:#9dd4ff;white-space:pre-wrap}#steps{display:flex;flex-wrap:wrap;gap:7px;margin:16px 0}
@media(max-width:670px){nav,main{grid-template-columns:1fr}}
</style>
<b>PANDA　 /　 RGB-D + PPO</b><h1>从一桌物体到三个投放位</h1>
<p>每次尝试后重新拍摄。选择同一布局的不同策略，再点选每次观察，查看当时的物体和决策。</p>
<nav id="summary"></nav><p><label>布局　<select id="seed"></select></label>　<label>策略　<select id="policy"><option value="0">空间排序</option><option value="1">就近优先</option><option value="2">空间排序 · 首次空夹</option></select></label></p>
<div id="steps"></div><main><figure>抓取区相机　·　绿色为所选目标<svg id="frame" viewBox="0 0 384 320"></svg></figure>
<article><b id="title"></b><div id="pick"></div><section id="objects"></section><p id="reason"></p></article></main>
<section id="log"></section>
<p>净空是夹爪闭合扫过的区域与邻物在分离轴上的间隔。阻挡表示不满足本轮的抓取条件。邻物位移为单次动作前后的最大平面位移。已损伤的物体不会再次抓取。</p>
<code id="cmd"></code>
<script>
const rows=ROWS,frames=FRAMES,el=id=>document.getElementById(id);
const shapes={bar:'长方块',round:'圆头块',cube:'方块'},status={pass:'放置成功',damage:'损伤',slip:'滑脱',empty:'空夹',contact:'邻物接触',placement:'未放稳',IK:'不可达'};
const table=(head,body)=>'<table><tr>'+head.map(s=>'<th>'+s+'</th>').join('')+'</tr>'+body.map(line=>'<tr>'+line.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</table>';
const names=['空间排序','就近优先','首次空夹后重规划'];
el('summary').innerHTML=names.map((name,i)=>{
 const group=rows.filter((r,j)=>j%3===i),log=group.flatMap(r=>r.log);
 return '<article>'+name+'<strong>'+group.reduce((s,r)=>s+r.count,0)+' / '+group.length*3+' 件放稳</strong><small>全部完成 '+group.filter(r=>r.success).length+' / '+group.length+' 桌 · 邻物接触 '+log.filter(l=>l.contacts.length).length+' 次</small></article>'
}).join('');
el('seed').innerHTML=rows.filter((r,i)=>i%3===0).map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');
function update(){
 const index=Number(el('seed').value)*3+Number(el('policy').value),row=rows[index];
 function step(i){
 const scan=row.scans[i],l=row.log[i];
 el('steps').innerHTML=row.scans.map((s,k)=>'<button class="'+(k===i?'on':'')+'" data-i="'+k+'">'+(k+1)+'　'+(row.log[k]?shapes[row.log[k].target]:'结束')+'</button>').join('');
 document.querySelectorAll('[data-i]').forEach(b=>b.onclick=()=>step(Number(b.dataset.i)));
 el('frame').innerHTML='<image href="data:image/png;base64,'+frames[index][i]+'" width="384" height="320"/>'+scan.objects.map((p,j)=>{
 const selected=l&&j===l.choice.index;
 return '<g transform="translate('+p.uv.join(' ')+') rotate('+(-p.yaw)+')" fill="none" stroke="'+(selected?'#5effa6':'#ffd381')+'" stroke-width="2"><rect x="'+(p.shape==='cube'?-27:-62)+'" y="-27" width="'+(p.shape==='cube'?54:124)+'" height="54"/>'+(selected?'<path d="M'+l.choice.offset*1250+' -38v76"/>':'')+'</g>'
 }).join('');
 el('title').textContent='观察 '+(i+1)+'　/　'+scan.time.toFixed(2)+' 秒';
 el('pick').textContent=l?'选择'+shapes[l.target]+' → 投放位 '+(l.slot+1):'结束，本桌放稳 '+row.count+' 件';
 el('objects').innerHTML=table(['物体','偏航','候选净空'],scan.objects.map((p,j)=>{
 const best=scan.candidates.find(c=>c.index===j);return [shapes[p.shape],p.yaw.toFixed(1)+'°',best?best.clearance_mm+' mm':'阻挡或已停用']
 }));
 el('reason').textContent=l?'结果 · '+status[l.reason]+'。夹爪峰值 '+l.peak_N+' N，搬运反馈 '+l.feedback_steps+' 次。':scan.issue||(!scan.objects.length?'抓取区内未检测到物体。':'没有可继续执行的安全候选。');
 }
 step(0);
 el('log').innerHTML=table(['顺序','目标','结果','投放位','净空 mm','邻物位移 mm','邻物接触'],row.log.map((l,i)=>[i+1,shapes[l.target],status[l.reason],l.slot+1,l.choice.clearance_mm,l.other_motion_mm,l.contacts.length?'有':'无']));
 el('cmd').textContent='复现　.\\\\.venv\\\\Scripts\\\\python.exe -m robot_grasp.clutter.clutter_lab --seed '+row.seed+' --order '+row.order+(row.fault?' --miss-once':'');
}
el('seed').onchange=el('policy').onchange=update;update();
</script></html>"""
    (REPORTS / "clutter_comparison.html").write_text(page.replace("ROWS",json.dumps(rows))
            .replace("FRAMES",json.dumps(frames)),encoding="utf-8")
