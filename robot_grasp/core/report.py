"""Write a self-contained local experiment viewer from paired evaluation data."""
from robot_grasp.paths import DATA_DIR, REPORTS
import json



def render():
    report = json.loads((DATA_DIR / "elastic_results.json").read_text(encoding="utf-8"))
    training = json.loads((DATA_DIR / "ppo_training.json").read_text(encoding="utf-8"))
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Panda · 弹性物体抓取评测</title>
<style>
body{margin:4% auto;padding:0 4%;max-width:1100px;background:#101b24;color:#e5edf3;font:16px/1.6 'Segoe UI',sans-serif}
h1{font-size:clamp(25px,4vw,38px);margin:0}h2{font-size:20px;margin:26px 0 10px}
p,small{color:#acc2ce}strong{color:#58dec5}button,select{color:inherit;background:#213847;border:1px solid #416073;padding:7px 15px;border-radius:6px;cursor:pointer;font:inherit}
.active{color:#0b2630;background:#58dec5}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:10px 8px;border-bottom:1px solid #334753}th{color:#a5bdcc;font-size:14px}td:first-child,th:first-child{text-align:left}
.bar{display:inline-block;width:12vw;max-width:170px;background:#263b4b;margin-right:12px}
.bar i{display:block;height:10px;background:#60acd9}tr:last-child i{background:#58dec5}
section{overflow:auto}svg{width:100%;background:#162733;border-radius:6px}code{color:#79c4f2;white-space:pre-wrap}
</style>
<strong>PANDA　 /　 MuJoCo</strong>
<h1>未知材质抓取实验</h1>
<p>每个物体完成 4 mm 试提后，从同一仿真状态分别运行四种策略。切换测试组，再选择样本查看力度变化。</p>
<button id="normal">普通组</button> <button id="hard">重物 · 低摩擦组</button>
<section id="summary"></section>
<h2>逐个物体对比　<select id="sample" aria-label="样本编号"></select></h2>
<p id="material"></p><section id="detail"></section>
<p>三次目标力分别在试提后、开始抬升和抬升 0.3 秒时设置。超过 0.85 N、压缩超过 8 mm 或滑脱会提前结束。</p>
<code id="command"></code>
<h2>PPO 训练期间每批平均回报</h2><svg id="chart" viewBox="0 0 900 140"></svg>
<p id="notes"></p>
<script>
const report=REPORT_DATA,training=TRAIN_DATA;
const el=id=>document.getElementById(id), policies=['fixed','high','tree','ppo'],labels=['固定低力','统一加力','原决策树','PPO'];
const table=(heads,rows)=>'<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function group(g){
 for(const k of ['normal','hard'])el(k).className=k===g?'active':'';
 const scores=report.summary[g];
 el('summary').innerHTML=table(['策略','成功','损伤','滑脱','平均峰值 N','平均最大压缩 mm'],policies.map((key,i)=>{
  const a=scores[key];
  return [labels[i],'<span class="bar"><i style="width:'+100*a.success/a.n+'%"></i></span>'+a.success+' / '+a.n,a.damage,a.lost,a.mean_peak_N.toFixed(3),a.mean_max_mm.toFixed(2)]
 }));
 const cases=report.episodes.filter(r=>r.hard===(g==='hard'));
 const menu=el('sample');
 menu.innerHTML=cases.filter(r=>r.policy==='ppo').map(r=>'<option value="'+r.seed+'">'+r.seed+' · PPO '+(r.success?'成功':'失败')+'</option>').join('');
 menu.onchange=()=>{
 const rows=cases.filter(r=>r.seed===Number(menu.value)),a=rows[0];
 el('material').textContent=a.mass_g+' g　/　摩擦系数 '+a.friction+'　/　单侧刚度 '+a.stiffness+' N/m　/　试提滑移 '+(a.slip_mm?.toFixed(2)??'—')+' mm';
 el('detail').innerHTML=table(['策略','结果','目标力 N','单指峰值 N','最大压缩 mm','结束时间 s'],policies.map((k,i)=>{
 const r=rows.find(x=>x.policy===k);
 return [labels[i],r.success?'<strong>成功</strong>':r.broken?(r.max_mm>8?'过度压缩':'过力'):r.lost?'滑脱':'未达标',r.actions.map(v=>v.toFixed(3)).join(' → '),r.peak_N.toFixed(3),r.max_mm.toFixed(2),r.end_s]
 }));
 el('command').textContent='复现　.\\\\.venv\\\\Scripts\\\\python.exe -m robot_grasp.core.material_lab --seed '+a.seed+(a.hard?' --hard':'');
 };
 menu.onchange();
}
for(const g of ['normal','hard'])el(g).onclick=()=>group(g);
group('normal');
const h=training.history,points=h.map((r,i)=>(42+830*i/Math.max(1,h.length-1))+','+(70-r.reward*26));
el('chart').innerHTML=[-2,0,2].map(v=>'<g transform="translate(0,'+(70-v*26)+')"><text x="10" y="5" fill="#acc2ce">'+v+'</text><path d="M40 0H885" stroke="#38515f"/></g>').join('')+'<polyline fill="none" stroke="#58dec5" stroke-width="3" points="'+points.join(' ')+'"/>';
el('notes').textContent=training.probes+' 个训练样本，'+h.length+' 次更新，共 '+h.reduce((s,r)=>s+r.episodes,0)+' 轮。曲线包含探索噪声，测试表采用确定性动作。损伤按仿真阈值判定。';
</script></html>"""
    (REPORTS / "comparison.html").write_text(page.replace("REPORT_DATA", json.dumps(report))
        .replace("TRAIN_DATA", json.dumps(training)), encoding="utf-8")


if __name__ == "__main__":
    render()

