"""Standalone RGB-D capture and paired grasp viewer."""
from robot_grasp.paths import REPORTS
import json
from robot_grasp.vision.rgbd import project


def render(rows, frames):
    for row in rows:
        for mode in ("truth", "rgbd", "shifted"):
            p = row[mode]["pose"]
            if p:
                p["uv"] = project(p["x"], p["y"], p["top"])
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Panda · RGB-D 抓取</title>
<style>
body{margin:32px auto;max-width:1040px;padding:0 4%;background:#101a23;color:#f2f5f7;font:16px/1.65 system-ui;font-variant-numeric:tabular-nums}
b{color:#55dbbe}h1{margin:6px 0;font-size:clamp(25px,4vw,38px)}h2{font-size:19px}p,small,th{color:#acc2d3}nav,main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
article,figure{background:#192a38;border-radius:10px;padding:14px;margin:0}strong{display:block;font-size:26px}main{grid-template-columns:1fr 1fr}
select,button{padding:8px;background:#1a3042;color:#fff;border:1px solid #436079;font:inherit;border-radius:6px}
svg{width:100%;display:block;margin:7px 0 0;border-radius:6px}section{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse}
td,th{text-align:right;padding:10px 7px;border-bottom:1px solid #30485b}td:first-child,th:first-child{text-align:left}code{color:#a4d6ff;white-space:pre-wrap}
@media(max-width:650px){main,nav{grid-template-columns:1fr}}
</style>
<b>PANDA　 /　 RGB-D + PPO</b><h1>视觉定位如何影响抓取？</h1>
<p id="intro"></p><nav id="stats"></nav>
<h2>相机观测与抓取方向</h2>
<label>样本　<select id="sample"></select></label>　<label>相机　<select id="camera"><option value="rgbd">正常标定</option><option value="shifted">安装偏移</option></select></label>
<p id="info"></p>
<main><figure>彩色图<svg viewBox="0 0 384 320" id="rgb"></svg></figure>
<figure>深度图 · 亮色较高，黑点为缺测<svg viewBox="0 0 384 320" id="depth"></svg></figure></main>
<p>黄线为视觉估计的物体轴向，白色虚线为真值参考，两者都按标称相机参数投影。短横线标出夹爪闭合方向。图像为推理前输入的压缩预览。</p>
<section id="detail"></section><p>角度误差按 180° 对称计算。定位误差指抓取前的平面中心偏差。若在搬运前或途中失败，不显示落点误差。</p>
<code id="cmd"></code>
<script>
const rows=ROWS,images=FRAMES;
const modes=['truth','rgbd','shifted'],names=['仿真真值','RGB-D','RGB-D 安装偏移'],shapes={cube:'方块',bar:'长方块',round:'圆头块'};
const el=id=>document.getElementById(id),menu=el('sample'),cam=el('camera');
const outcome=s=>({pass:'成功',damage:'损伤',slip:'滑脱',placement:'未放稳',IK:'不可达'}[s.reason]||'未识别');
el('intro').textContent='同一批 '+rows.length+' 个物体，均使用带噪声和 100 ms 延迟的触觉反馈 PPO。偏移组的相机横纵各错位 1 mm，绕竖轴偏转 1°。';
el('stats').innerHTML=modes.map((k,i)=>{
 const all=rows.map(r=>r[k]),det=all.filter(s=>s.pose),avg=det.reduce((v,s)=>v+s.xy_mm,0)/Math.max(1,det.length);
 return '<article>'+names[i]+'<strong>'+all.filter(s=>s.success).length+' / '+rows.length+' 成功</strong><small>'+(i?'形状正确 '+all.filter(s=>s.correct).length+' 次 · 平均 '+avg.toFixed(2)+' mm':'使用场景给出的形状和姿态')+'</small></article>'
}).join('');
menu.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+' · '+shapes[r.shape]+' · '+outcome(r.rgbd)+'</option>').join('');
function marker(p,color,dash){
 if(!p)return '';
 return '<g transform="translate('+p.uv.join(' ')+') rotate('+(-p.yaw)+')" stroke="'+color+'" stroke-width="1.8" stroke-dasharray="'+dash+'"><path d="M-42 0H42M0 -18V18"/><circle r="4" fill="none"/></g>'
}
function update(){
 const row=rows[Number(menu.value)],k=cam.value,p=row[k].pose,t=row.truth.pose;
 el('info').textContent=(row.hard?'困难组':'普通组')+' · '+(p?shapes[p.shape]+'　X '+(p.x*1000).toFixed(2)+' mm　Y '+(p.y*1000).toFixed(2)+' mm　顶面 '+(p.top*1000).toFixed(2)+' mm　偏航 '+p.yaw.toFixed(2)+'°':'未检测到物体');
 ['rgb','depth'].forEach((id,j)=>el(id).innerHTML='<image width="384" height="320" href="data:image/png;base64,'+images[row.seed][k][j]+'"/>'+marker(p,'#ffce34','none')+marker(t,'white','4 4'));
 el('detail').innerHTML='<table><tr><th>输入</th><th>形状</th><th>定位 mm</th><th>角差 °</th><th>指力峰值 N</th><th>落点 mm</th><th>结果</th></tr>'+modes.map((mode,i)=>{
 const s=row[mode];return '<tr>'+[names[i],s.pose?shapes[s.pose.shape]:'—',s.xy_mm??'—',s.yaw_deg??'—',s.peak_N??'—',s.success?s.error_mm:'—',outcome(s)].map(v=>'<td>'+v+'</td>').join('')+'</tr>'
 }).join('')+'</table>';
 el('cmd').textContent='重播　.\\\\.venv\\\\Scripts\\\\python.exe -m robot_grasp.vision.vision_lab --seed '+row.seed+' --shape '+row.shape+' --mode '+k+(row.hard?' --hard':'')
}
cam.onchange=menu.onchange=update;update()
</script></html>"""
    (REPORTS / "vision_comparison.html").write_text(page.replace("ROWS",json.dumps(rows))
        .replace("FRAMES",json.dumps(frames)),encoding="utf-8")
