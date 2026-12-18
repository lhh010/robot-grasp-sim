"""Build an offline paired trace viewer from carry_results.json."""
from robot_grasp.paths import DATA_DIR, REPORTS


def render():
    data = (DATA_DIR / "carry_results.json").read_text(encoding="utf-8")
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Panda · 搬运扰动实验</title>
<style>
body{margin:40px auto;padding:0 4%;max-width:990px;background:#111c27;color:#edf4fa;font:16px/1.6 system-ui}
h1{font-size:clamp(25px,4vw,38px);margin:4px 0}p{color:#b1c4d3}b{color:#6bdbcc}
button,select{background:#1d3143;color:inherit;border:1px solid #40586b;border-radius:8px;padding:9px;font:inherit;cursor:pointer}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(184px,1fr));gap:9px;margin:22px 0}
button{text-align:left;padding:14px}button.active{border-color:#6bdbcc}strong{font-size:23px;display:block}
.old{color:#ffc073}.new{color:#6bdbcc}svg{width:100%;background:#162634;border-radius:10px}text{fill:#b1c4d3;font-size:14px}
code{color:#afdeff;white-space:pre-wrap}small{color:#bdcddb}
</style>
<b>PANDA　/　MuJoCo　·　20 Hz</b><h1>搬运中的触觉反馈</h1>
<p>每张卡片显示同一批物体的成功次数。选择工况和样本，比较两套控制器从搬运开始后的表现。</p>
<nav id="tabs"></nav>
<label>样本　<select id="sample"></select></label>　<span id="meta"></span>
<p id="out"></p><div id="plots"></div>
<p>横轴为搬运时间（秒）。紫色区域是外力作用时段，红色虚线是损伤阈值。曲线每 50 毫秒采样，超限判定每 2 毫秒进行。未进入搬运或中途失败时，曲线会缺失或提前结束。</p>
<code id="cmd"></code>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id), scenes={quiet:'无扰动',pulse:'突发外力',shift:'配重移动',both:'叠加扰动'};
const menu=el('sample'),colors=['#ffc073','#6bdbcc'];
function outcome(r){return r.success?'成功':!r.ready?'搬运前失败':r.lost?'滑脱':r.broken?'损伤':'未达标'}
function draw(pair,index,title,lo,hi,limit){
 const a=pair[0],x=t=>135+760*t/1.5,y=v=>118-100*(v-lo)/(hi-lo);
 let s='<svg viewBox="0 0 925 155"><text x="12" y="30">'+title+'</text>';
 if(['both','pulse'].includes(a.scene))s+='<rect x="'+x(a.pulse_s)+'" y="18" width="71" height="100" fill="#795f9a66"/>';
 for(const v of [lo,(lo+hi)/2,hi])s+='<text text-anchor="end" x="126" y="'+(y(v)+5)+'">'+Number(v.toFixed(2))+'</text><path d="M135 '+y(v)+'H895" stroke="#354b60"/>';
 if(limit)s+='<path d="M135 '+y(limit)+'H895" stroke="#ff8181" stroke-dasharray="5 5"/>';
 for(let i=0;i<=5;i++)s+='<text x="'+x(i*.3)+'" text-anchor="middle" y="142">'+(i*.3).toFixed(1)+'</text>';
 pair.forEach((r,i)=>{const pts=r.trace.map(t=>x(t[0])+','+y(index===2?Math.max(t[2],t[3]):t[index]));
 s+='<polyline points="'+pts.join(' ')+'" stroke="'+colors[i]+'" stroke-width="2.8" fill="none"/>'});
 return s+'</svg>'
}
function group(g){
 const rows=data.rows.filter(r=>r.scene===g);
 for(const k in scenes)el(k).className=g===k?'active':'';
 const old=rows.filter(r=>r.policy==='ppo'),newer=rows.filter(r=>r.policy==='feedback');
 const prior=menu.value;
 menu.innerHTML=old.map((r,i)=>'<option value="'+i+'">'+r.seed+' · '+outcome(r)+' → '+outcome(newer[i])+'</option>').join('');
 if(prior)menu.value=prior;
 menu.onchange=()=>{
 const i=Number(menu.value),p=[old[i],newer[i]],a=p[0];
 el('meta').textContent=a.mass_g+' g　/　'+a.stiffness+' N/m　/　摩擦系数 '+a.friction;
 el('out').innerHTML=p.map((r,j)=>'<span class="'+(j?'new':'old')+'">'+(j?'反馈 PPO':'原 PPO')+'　'+outcome(r)+'　峰值 '+r.peak_N+' N</span>').join('　　 ');
 const traces=p.flatMap(r=>r.trace);
 el('plots').innerHTML=draw(p,1,'目标力 N',.35,.85)+draw(p,2,'指力 N',0,Math.max(1,...traces.map(t=>Math.max(t[2],t[3]))),.85)+draw(p,6,'滑移 mm',Math.min(-1,...traces.map(t=>t[6])),Math.max(4,...traces.map(t=>t[6])))+draw(p,5,'压缩 mm',0,9,8)+draw(p,7,'重心 mm',-5,5);
 el('cmd').textContent='复现　.\\\\.venv\\\\Scripts\\\\python.exe -m robot_grasp.tactile.carry_lab --scene '+g+' --seed '+a.seed+(a.hard?' --hard':'');
 };menu.onchange()
}
for(const g in scenes){
 const a=data.summary[g].ppo,b=data.summary[g].feedback;
 el('tabs').innerHTML+='<button id="'+g+'">'+scenes[g]+' · 共 '+a.n+' 次<strong><span class="old">'+a.success+'</span> → <span class="new">'+b.success+'</span></strong><small>损伤 '+a.damage+' → '+b.damage+'　滑脱 '+a.lost+' → '+b.lost+'</small></button>'
}
for(const g in scenes)el(g).onclick=()=>group(g);
group('both')
</script></html>"""
    (REPORTS / "carry_comparison.html").write_text(page.replace("PAYLOAD", data), encoding="utf-8")


if __name__ == "__main__":
    render()
