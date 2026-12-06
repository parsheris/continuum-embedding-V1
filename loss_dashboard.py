from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import os

METRICS = "checkpoints/stage_b_29m/metrics.jsonl"

HTML = r"""
<!DOCTYPE html>
<html>
<head>
<title>Continuum Training Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
body {
    background:#090d14; color:#e5e7eb;
    font-family:Arial,sans-serif; padding:35px;
}
h1 {font-size:26px}
.cards {
    display:grid; grid-template-columns:repeat(4,1fr);
    gap:15px; margin:25px 0;
}
.card {
    background:#141b27; padding:22px;
    border-radius:12px;
}
.label {color:#8995a8;font-size:12px}
.value {font-size:26px;margin-top:10px;font-weight:bold}
.panel {
    background:#141b27;padding:25px;
    border-radius:12px;height:420px;
}
canvas {width:100%!important;height:100%!important}
</style>
</head>
<body>
<h1>CONTINUUM EMBEDDING V1</h1>
<p>Stage B Training Monitor · Live metrics</p>

<div class="cards">
<div class="card"><div class="label">TRAINING LOSS</div><div class="value" id="loss">--</div></div>
<div class="card"><div class="label">TOTAL PROGRESS</div><div class="value" id="progress">--</div></div>
<div class="card"><div class="label">CURRENT EPOCH</div><div class="value" id="epoch">--</div></div>
<div class="card"><div class="label">PAIRS / SECOND</div><div class="value" id="speed">--</div></div>
<div class="card"><div class="label">LEARNING RATE</div><div class="value" id="lr">--</div></div>
<div class="card"><div class="label">CURRENT STEP</div><div class="value" id="step">--</div></div>
<div class="card"><div class="label">STEPS REMAINING</div><div class="value" id="remaining">--</div></div>
<div class="card"><div class="label">ESTIMATED TIME LEFT</div><div class="value" id="eta">--</div></div>
</div>

<div class="panel">
<canvas id="chart"></canvas>
</div>

<script>
const TOTAL=29060;
const ctx=document.getElementById('chart');
const chart=new Chart(ctx,{
 type:'line',
 data:{datasets:[
 {label:'Raw loss',data:[],borderColor:'#64748b',pointRadius:0,borderWidth:1},
 {label:'100-step moving average',data:[],borderColor:'#38bdf8',pointRadius:0,borderWidth:2}
 ]},
 options:{
 responsive:true,maintainAspectRatio:false,
 animation:false,
 scales:{
 x:{type:'linear',title:{display:true,text:'Training Step'},ticks:{color:'#aaa'},grid:{color:'#273244'}},
 y:{title:{display:true,text:'Loss'},ticks:{color:'#aaa'},grid:{color:'#273244'}}
 },
 plugins:{legend:{labels:{color:'#fff'}}}
 }
});

async function update(){
 try {
 const res=await fetch('/metrics');
 const data=await res.json();
 const rows=data.filter(x=>x.type==='train');
 if(!rows.length)return;

 const last=rows[rows.length-1];
 const step=last.step;
 const remaining=Math.max(0,TOTAL-step);
 const secondsPerStep=last.elapsed_sec/step;
 const eta=remaining*secondsPerStep;

 document.getElementById('loss').textContent=last.loss.toFixed(6);
 document.getElementById('progress').textContent=(step/TOTAL*100).toFixed(2)+'%';
 document.getElementById('epoch').textContent=(last.epoch+1)+' / 2';
 document.getElementById('speed').textContent=last.pairs_per_second.toFixed(1);
 document.getElementById('lr').textContent=last.lr.toExponential(3);
 document.getElementById('step').textContent=step.toLocaleString();
 document.getElementById('remaining').textContent=remaining.toLocaleString();
 document.getElementById('eta').textContent=
 Math.floor(eta/3600)+'h '+Math.floor(eta%3600/60)+'m';

 let raw=[],smooth=[];
 rows.forEach((r,i)=>{
 raw.push({x:r.step,y:r.loss});
 const subset=rows.slice(Math.max(0,i-4),i+1);
 smooth.push({x:r.step,y:subset.reduce((s,v)=>s+v.loss,0)/subset.length});
 });
 chart.data.datasets[0].data=raw;
 chart.data.datasets[1].data=smooth;
 chart.update('none');
 } catch(e){console.log(e);}
}
update();
setInterval(update,5000);
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics":
            try:
                with open(METRICS) as f:
                    rows=[json.loads(line) for line in f if line.strip()]
                body=json.dumps(rows).encode()
            except Exception as e:
                body=json.dumps({"error":str(e)}).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Access-Control-Allow-Origin","*")
            self.end_headers()
            self.wfile.write(body)
        else:
            body=HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type","text/html")
            self.end_headers()
            self.wfile.write(body)

print("Dashboard: http://localhost:8765")
HTTPServer(("0.0.0.0",8765),Handler).serve_forever()
