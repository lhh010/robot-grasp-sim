"""Generate a standalone, offline comparison including aligned sensor traces."""
from robot_grasp.paths import DATA_DIR, REPORTS
import json



def render():
    report = json.loads((DATA_DIR / "sensor_results.json").read_text(encoding="utf-8"))
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Panda · 触觉误差对照实验</title>
<style>
*{box-sizing:border-box}body{margin:36px auto;padding:0 4%;max-width:1150px;background:#101923;color:#eef4fc;font:16px/1.65 system-ui;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,4vw,36px);margin:4px 0}h2{font-size:20px;margin:26px 0 10px}p,small{color:#aac0d3}b{color:#6bdecd}
section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:10px 14px;text-align:right;border-bottom:1px solid #2a4052}th{font-weight:500;color:#aac0d3}td:first-child,th:first-child{text-align:left}
button,select{border:1px solid #486479;color:inherit;background:#1b3143;border-radius:6px;padding:7px 12px;font:inherit;cursor:pointer}
tr.on{background:#1e3443}.on button{border-color:#65dbbf}svg{width:100%;min-width:640px;display:block;background:#172633;margin-bottom:6px;border-radius:6px}text{font:14px system-ui;fill:#c2d4e1}
code{color:#afdeff;white-space:pre-wrap}label{display:inline-block;margin:0 15px 8px 0}
</style>
<b>PANDA　/　MuJoCo　·　20 Hz</b>
<h1>触觉误差对抓取的影响</h1>
<p id="intro"></p>
<section id="stats"></section><p id="consistent"></p>
<small>表格为成功次数。选择左侧工况查看逐个样本。最后一列按同一个物体比较鲁棒 PPO 与原 PPO 的结果。</small>
<h2 id="title"></h2>
<label>物体　<select id="sample"></select></label>
<label>图中指力　<select id="side"><option value="0">左指</option><option value="1">右指</option></select></label>
<p id="meta"></p><section id="case"></section>
<p id="legend"></p>
<section id="plots"></section>
<p>横轴为搬运时间（秒）。紫色区间表示施加外力，虚线是损伤阈值。传感器读数按送达时刻绘制，其他轨迹按控制区间结束时刻绘制。最初的空白表示尚未收到数据。超限在 2 毫秒步长下判定，50 毫秒采样可能漏掉尖峰。提前终止时曲线会截断。</p>
<code id="cmd"></code>
<script>
const data=PAYLOAD;
const names={clean:'理想触觉',noise:'仅噪声',delay:'仅延迟',mixed:'噪声和延迟',stress:'高噪声和长延迟'};
const policies=['feedback','filtered','robust'],labels=['原 PPO','原 PPO 加滤波','鲁棒 PPO'],colors=['#ffc480','#9db6ff','#51ddbf'];
const el=id=>document.getElementById(id),menu=el('sample'),side=el('side');
const rows=(g,k)=>data.rows.filter(r=>r.profile===g&&r.policy===k).sort((a,b)=>a.seed-b.seed);
const cases=Object.keys(names),groups=Object.fromEntries(cases.map(g=>[g,policies.map(k=>rows(g,k))]));
const n=groups.clean[0].length;
const scenes={both:'突发外力与重心变化叠加',pulse:'突发外力',shift:'重心移动',quiet:'无外加扰动'};
el('intro').textContent=scenes[data.rows[0].scene]+'。每组使用相同的 '+n+' 个物体，三套策略共享初始状态和误差序列。';
const passed=policies.map((_,i)=>groups.clean[i].filter((r,j)=>cases.every(g=>groups[g][i][j].success)).length);
el('consistent').textContent='五种工况都成功的物体数　'+labels.map((l,i)=>l+' '+passed[i]+'/'+n).join('　·　');
function table(head,body){
 return '<table><thead><tr>'+head.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function status(r){return r.success?'成功':!r.ready?'搬运前失败':r.lost?'滑脱':r.broken?'损伤':'未达标'}
function plot(title,series,lo,hi,limit){
 const vs=series.flat().map(p=>p[1]);
 lo=Math.min(lo,...vs);hi=Math.max(hi,...vs);
 const x=t=>168+t*515,y=v=>116-100*(v-lo)/(hi-lo);
 let out='<svg viewBox="0 0 970 148"><text x="14" y="30">'+title+'</text>';
 const r=groups[el('title').dataset.profile][0][Number(menu.value)];
 if(['pulse','both'].includes(r.scene)) out+='<rect x="'+x(r.pulse_s)+'" y="16" width="72.1" height="100" fill="#855fa455"/>';
 for(const v of [lo,(lo+hi)/2,hi])out+='<text text-anchor="end" x="158" y="'+(y(v)+5)+'">'+Number(v.toFixed(2))+'</text><path d="M168 '+y(v)+'H941" stroke="#344b61"/>';
 for(let i=0;i<=5;i++)out+='<text text-anchor="middle" x="'+x(i*.3)+'" y="138">'+(i*.3).toFixed(1)+'</text>';
 if(limit)out+='<path d="M168 '+y(limit)+'H941" stroke="#ff8585" stroke-dasharray="5 5"/>';
 series.forEach((s,i)=>{out+='<polyline stroke="'+colors[i]+'" stroke-width="2.3" fill="none" points="'+s.map(([t,v])=>x(t)+','+y(v)).join(' ')+'"/>'});
 return out+'</svg>'
}
function select(g){
 el('stats').innerHTML=table(['工况','噪声倍率','延迟 ms',...labels,'改善 / 退步'],cases.map(k=>{
 const [a,_,c]=groups[k],wins=c.filter((r,i)=>r.success&&!a[i].success).length,losses=c.filter((r,i)=>!r.success&&a[i].success).length;
 return ['<button data-case="'+k+'">'+names[k]+'</button>',data.profiles[k][0],data.profiles[k][1]*50,...policies.map((p,i)=>'<span style="color:'+colors[i]+'">'+data.summary[k][p].success+' / '+n+'</span>'),wins+' / '+losses]
 }));
 document.querySelectorAll('[data-case]').forEach(b=>{b.onclick=()=>select(b.dataset.case);if(b.dataset.case===g)b.closest('tr').className='on'});
 const group=groups[g],prev=menu.value;
 el('title').dataset.profile=g;
 el('title').textContent=names[g]+' · 逐次对比';
 menu.innerHTML=group[0].map((r,i)=>'<option value="'+i+'">'+r.seed+' · '+status(r)+' → '+status(group[2][i])+'</option>').join('');
 if(prev)menu.value=prev;
 function update(){
 const triplet=group.map(a=>a[Number(menu.value)]),a=triplet[0],j=Number(side.value);
 el('meta').textContent=a.mass_g+' g　/　'+a.stiffness+' N/m　/　摩擦系数 '+a.friction+'　/　'+(a.hard?'困难组':'普通组');
 el('case').innerHTML=table(['策略','结果','指力峰值 N','最大压缩 mm','搬运最大滑移 mm'],triplet.map((r,i)=>[labels[i],status(r),r.peak_N,r.max_mm,r.ready?r.peak_drift_mm:'—']));
 el('legend').innerHTML=labels.map((l,i)=>'<span style="color:'+colors[i]+'">━ '+l+'</span>').join('　　 ');
 const trace=k=>triplet.map(r=>r.trace.map(t=>[t[0],t[k]]));
 const packets=triplet.map(r=>r.packets.flatMap((p,i)=>p?[[i*.05,p[j]]]:[]));
 el('plots').innerHTML=plot('传感读数 N',packets,0,1)+plot('实际指力 N',trace(2+j),0,1,.85)+plot('目标力 N',trace(1),.35,.85)+plot('滑移 mm',trace(6),-1,4)+plot('压缩 mm',trace(5),0,9,8);
 el('cmd').textContent='复现　.\\\\.venv\\\\Scripts\\\\python.exe -m robot_grasp.tactile.sensor_lab --profile '+g+' --scene '+a.scene+' --seed '+a.seed+(a.hard?' --hard':'');
 }
 menu.onchange=side.onchange=update;update();
}
select('mixed')
</script></html>"""
    (REPORTS / "sensor_comparison.html").write_text(page.replace("PAYLOAD",
        json.dumps(report, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    render()
