"""LiteLLM usage snapshot, Python 3.9+."""
import argparse
import getpass
from decimal import Decimal
import json
import math
import os
import ssl
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, HTTPSHandler, Request


try:
    from app import config
except ImportError:
    config = None


def setting(name):
    if os.getenv(name):
        return os.getenv(name)
    if config is not None:
        try:
            return config.env(name)
        except KeyError:
            pass


UTC = timezone.utc
BJ = timezone(timedelta(hours=8))
MINUTE = timedelta(minutes=1)

OUTPUT_TPS_LIMITS = {
    'qwen-3.8': 300,
    'Qwen4-35B-A3B-FP8': 100,
}
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def client(base, ca, insecure):
    base = base.strip().rstrip('/')
    for suffix in ('/docs', '/openapi.json', '/v1'):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    key = setting('LITELLM_MASTER_KEY') or os.getenv('LITELLM_API_KEY') or getpass.getpass('LiteLLM Key（隐藏输入）: ').strip()
    if not key:
        raise ValueError('缺少 Key')
    context = ssl._create_unverified_context() if insecure else ssl.create_default_context(cafile=ca)
    opener = build_opener(NoRedirect(), HTTPSHandler(context=context))

    def fetch(start, end, page, size):
        fmt = '%Y-%m-%d %H:%M:%S'
        params = dict(start_date=start.astimezone(UTC).strftime(fmt),
                      end_date=end.astimezone(UTC).strftime(fmt), page=page, page_size=size)
        req = Request(base + '/spend/logs/v2?' + urlencode(params),
                      headers={'Authorization': 'Bearer ' + key, 'Accept': 'application/json'})
        for attempt in range(3):
            try:
                with opener.open(req, timeout=45) as resp:
                    return json.load(resp)
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f'HTTP {exc.code}') from None
            except (URLError, OSError) as exc:
                if attempt == 2:
                    raise RuntimeError(type(getattr(exc, 'reason', exc)).__name__) from None
            time.sleep(2 ** attempt)
    return fetch


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def timestamp(value):
    dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).astimezone(BJ)

def first_token(row, start):
    status = str(row.get('status') or '').lower()
    if status in ('failure', 'failed', 'error', 'cancelled', 'canceled', 'timeout'):
        return 'failed'
    meta = row.get('metadata')
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    proxy = meta.get('proxy_server_request') if isinstance(meta, dict) else None
    body = proxy.get('body') if isinstance(proxy, dict) else None
    for source in (row, meta, body):
        if isinstance(source, dict) and str(source.get('stream')).lower() == 'false':
            return 'nonstream'
    if not row.get('completionStartTime') or not row.get('endTime'):
        return 'missing'
    try:
        first = timestamp(row['completionStartTime'])
        end = timestamp(row['endTime'])
    except (ValueError, TypeError, OverflowError):
        return 'invalid'
    if first == end:
        return 'same_end'
    if not start < first < end:
        return 'invalid'
    return (first - start).total_seconds()


def numeric(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        n = Decimal(str(value))
        return n if n.is_finite() and n >= 0 else None
    except (ValueError, ArithmeticError):
        return None


def normalize(row):
    start = timestamp(row['startTime'])
    try:
        end = timestamp(row.get('endTime'))
    except (ValueError, OverflowError):
        end = None
    total = row.get('total_tokens')
    return (start, total if number(total) else None, first_token(row, start),
            row.get('model'), end, numeric(row.get('prompt_tokens')),
            numeric(row.get('completion_tokens')))


def collect(fetch, start, end, size):
    seen = {}
    expected = None
    for page in range(1, 10001):
        obj = fetch(start, end, page, size)
        if not isinstance(obj, dict) or not isinstance(obj.get('data'), list):
            raise RuntimeError('响应结构异常')
        if obj.get('page', page) != page:
            raise RuntimeError('页码异常')
        if page == 1 and obj.get('total_is_capped') is False:
            expected = obj.get('total')
        rows = obj['data']
        if not rows:
            break
        before = len(seen)
        for row in rows:
            rid = row.get('request_id') if isinstance(row, dict) else None
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError('缺少 request_id')
            record = normalize(row)
            if rid in seen and seen[rid] != record:
                raise RuntimeError('重复 ID 数据冲突')
            seen[rid] = record
        if len(seen) == before:
            raise RuntimeError('分页重复')
        if expected is not None and len(seen) >= expected:
            break
    else:
        raise RuntimeError('分页达到保护上限')
    if expected is not None and len(seen) != expected:
        raise RuntimeError('分页去重数与 total 不符')
    valid = [r for r in seen.values() if start <= r[0] < end]
    if seen and not valid and any(r[0] != end for r in seen.values()):
        raise RuntimeError('时间范围异常')
    return valid


def floor_minute(dt):
    return dt.replace(second=0, microsecond=0)


TITLES = {
    'requests': '过去24小时请求数',
    'tokens': '过去24小时总 Token',
    'peak_rpm': '过去24小时峰值 RPM',
    'p50': '过去24小时 TTFT P50 · 秒',
    'p95': '过去24小时 TTFT P95 · 秒',
}


def minutes(start, end):
    minute = floor_minute(start)
    while minute < end:
        yield minute
        minute += MINUTE


def waits(values):
    values = sorted(v for v in values if isinstance(v, float))
    n = len(values)
    return {'n': n, **{key: round(values[(n*p+99)//100-1], 6) if n else None
                       for key, p in [('P50', 50), ('P95', 95), ('P99', 99), ('MAX', 100)]}}


def trend(rows, start, end):
    groups = defaultdict(list)
    for dt, _, wait, *_ in rows:
        if start <= dt < end:
            groups[floor_minute(dt)].append(wait)
    return [dict(t=m.strftime('%m-%d %H:%M'), rpm=len(groups[m]), **waits(groups[m]))
            for m in minutes(start, end)]


def utilization(rows, start, end):
    # Spread completion tokens across the full request, then clip to the window.
    tokens = defaultdict(Decimal)
    valid = defaultdict(int)
    skipped = defaultdict(int)
    for dt, _, _, model, finish, prompt, output in rows:
        if model not in OUTPUT_TPS_LIMITS or dt >= end or (finish and finish <= start):
            continue
        if not finish or finish <= dt or prompt is None or output is None:
            skipped[model] += 1
            continue
        valid[model] += 1
        duration = Decimal(str((finish-dt).total_seconds()))
        left, right = max(dt, start), min(finish, end)
        for m in minutes(left, right):
            overlap = min(right, m+MINUTE) - max(left, m)
            tokens[model, m] += output * Decimal(str(overlap.total_seconds())) / duration

    result = []
    for model, limit in OUTPUT_TPS_LIMITS.items():
        points = []
        for m in minutes(start, end):
            ratio = min(tokens[model, m] / 60, Decimal(limit)) / limit
            points.append(round(float(ratio * 100), 2) if valid[model] else None)
        result.append(dict(points=points, count=valid[model], skipped=skipped[model], limit=limit))
    return result


def render(rows, end):
    start = end - timedelta(hours=24)
    active = [r for r in rows if start <= r[0] < end]
    ranges = {'24h': start, 'today': end.replace(hour=0, minute=0, second=0),
              '3h': end-timedelta(hours=3), '1h': end-timedelta(hours=1)}
    series = {name: trend(active, left, end) for name, left in ranges.items()}
    stats = waits(r[2] for r in active)
    total = sum(r[1] for r in active) if active and all(r[1] is not None for r in active) else None
    summary = dict(requests=len(active), tokens=total,
                   peak_rpm=max(r['rpm'] for r in series['24h']),
                   p50=stats['P50'], p95=stats['P95'])
    cards = []
    for key, title in TITLES.items():
        value = summary[key]
        label = '—' if value is None else (f'{value:,.3f}' if key in ('p50','p95') else f'{value:,}')
        cards.append(f'<section>{title}<strong>{label}</strong></section>')
    payload = dict(series=series, models=utilization(rows, start, end))
    return (HTML.replace('CARDS', ''.join(cards))
            .replace('WINDOW', f'{start:%Y-%m-%d %H:%M:%S} 至 {end:%Y-%m-%d %H:%M:%S}')
            .replace('SAMPLES', f"{stats['n']:,} / {len(active):,}")
            .replace('PAYLOAD', json.dumps(payload, separators=(',', ':'), allow_nan=False)))


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LiteLLM | 过去 24 小时</title>
<style>
*{box-sizing:border-box}body{font:14px/1.55 system-ui,sans-serif;background:#f3f6fa;color:#15334a;margin:0}
main{max-width:1280px;margin:auto;padding:26px 3%}h1,h2,h3,p{margin:0}h1{font-size:26px}h2{font-size:19px}h3{font-size:16px}
header,.bar{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
p,section,small{color:#556b81;font-size:13px}small{font-weight:400}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}
article,section{background:white;border:1px solid #dee6ef;border-radius:14px;padding:18px}
strong{display:block;color:#123c52;font-size:clamp(19px,2vw,28px);margin-top:8px;font-variant-numeric:tabular-nums}
article{margin-bottom:18px}select{padding:7px;border-radius:7px;border:1px solid #cbd8e5;color:inherit;background:white;margin-left:6px}
label{margin-left:10px}.tip{background:#f3f7fa;padding:8px 12px;margin:12px 0;color:#193e58;border-radius:6px;font-variant-numeric:tabular-nums}
canvas{width:100%;height:315px;display:block;touch-action:pan-y}#util{height:330px}
@media print{article{break-inside:avoid}main{padding:0}.grid{grid-template-columns:repeat(5,1fr)}section{padding:6px}}
</style><main><header><h1>LiteLLM 用量概览</h1><p>北京时间　WINDOW</p></header>
<div class="grid">CARDS</div>
<article><div class="bar"><h2>每分钟用量与首响应等待</h2><div>
<label>时间范围<select id="range"><option value="today">今日</option><option value="3h">最近 3 小时</option><option value="1h">最近 60 分钟</option><option selected value="24h">过去 24 小时</option></select></label>
<label>TTFT<select id="pct"><option>P95</option><option selected>P99</option><option>MAX</option><option>P50</option></select></label>
</div></div><p class="tip" id="tip"></p><canvas id="usage"></canvas>
<p>过去 24 小时 TTFT 有效样本 SAMPLES。无样本的分钟在图中按 0 显示，分位数只用有效请求。首尾分钟可能不完整。</p></article>
<article><div class="bar"><h2>模型输出利用率 · 过去 24 小时</h2><small>util%　按分钟统计</small></div>
<p class="tip" id="info"></p><canvas id="util"></canvas>
<p>按请求与每分钟的重叠时长分摊输出 Token，除以 60 后与模型的输出 TPS 上限比较，最高显示 100%。该值反映输出吞吐量占比，GPU 利用率需另行采集。</p>
</article></main>
<script>
const data=PAYLOAD;
const el=id=>document.getElementById(id);
const models=['qwen-3.8','qwen-4'];
function draw(isUtil,mouse){
  const canvas=el(isUtil?'util':'usage'), c=canvas.getContext('2d');
  const w=canvas.clientWidth,h=canvas.clientHeight,d=window.devicePixelRatio||1;
  canvas.width=w*d;canvas.height=h*d;c.scale(d,d);c.font='12px system-ui';
  const rows=data.series[isUtil?'24h':el('range').value], p=el('pct').value;
  const tip=el(isUtil?'info':'tip');
  if(!rows.length){tip.textContent='当前范围暂无完整记录';return}
  const width=Math.max(1,w-94), last=rows.length-1;
  const x=i=>59+width*i/(last||1);
  const index=mouse==null?last:Math.min(last,Math.max(0,Math.round((mouse-59)*last/width)));
  const row=rows[index];
  const lines=isUtil?data.models.map((m,i)=>[models[i],m.points,
    'util%  ·  '+m.limit+' tok/s  ·  '+m.count+' 条有效请求'+(m.skipped?'  ·  跳过 '+m.skipped+' 条':'')]):
    [['RPM',rows.map(r=>r.rpm),'请求 / 分钟'],['TTFT '+p,rows.map(r=>r[p]??0),'秒']];
  const percent=v=>v==null?'无有效记录':v.toFixed(2)+'%';
  tip.textContent=row.t+'　'+(isUtil?lines.map(([name,v])=>name+'  '+percent(v[index])).join('　'):
   'RPM  '+row.rpm+'　TTFT '+p+'  '+(row.n?row[p].toFixed(3)+' s':'0（无样本）')+'　有效样本 '+row.n);
  lines.forEach(([title,v,unit],j)=>{
    const top=30+j*(h-22)/2, height=(h-22)/2-44;
    const color=(isUtil?['#087e75','#6952bc']:['#156aa1','#bc5629'])[j];
    const peak=isUtil?100:Math.max(1,...v);
    c.textAlign='left';c.fillStyle=color;c.font='bold 14px system-ui';c.fillText(title,59,top-11);
    c.font='12px system-ui';c.fillStyle='#586e80';c.fillText(unit,150,top-11,w-155);
    for(const f of [0,.5,1]){
      const y=top+height*(1-f);c.fillStyle='#e6ebf1';c.fillRect(59,y,width,1);
      c.fillStyle='#586e80';c.textAlign='right';c.fillText(+(peak*f).toPrecision(4)+(isUtil?'%':''),51,y+4);
    }
    if(v.every(t=>t==null)){c.textAlign='left';c.fillText('无有效记录',70,top+25);return}
    const y=i=>top+height*(1-v[i]/peak);
    c.beginPath();v.forEach((_,i)=>c.lineTo(x(i),y(i)));c.strokeStyle=color;c.lineWidth=1.45;c.stroke();
    c.fillStyle='#18364a55';c.fillRect(x(index),top,1,height);
    c.beginPath();c.arc(x(index),y(index),3.8,0,Math.PI*2);c.fillStyle=color;c.fill();
  });
  c.fillStyle='#586e80';c.textAlign='center';
  const ticks=Math.min(last,Math.max(1,Math.floor(width/85)));
  for(let i=0;i<=ticks;i++){
    const k=Math.round(last*i/(ticks||1));c.fillText(rows[k].t.slice(-5),x(k),h-5);
  }
}
for(const id of ['usage','util']){
  const canvas=el(id);
  canvas.onpointermove=e=>draw(id==='util',e.offsetX);
  canvas.onpointerleave=()=>draw(id==='util');
}
el('range').onchange=el('pct').onchange=()=>draw(false);
window.onresize=()=>{draw(false);draw(true)};
window.onresize();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', nargs='?')
    parser.add_argument('--url')
    parser.add_argument('--ca')
    parser.add_argument('--insecure', action='store_true')
    parser.add_argument('--page-size', type=int, default=200)
    parser.add_argument('--lookback-hours', type=float, default=24)
    parser.add_argument('--out', type=Path, default=Path('report.html'))
    args = parser.parse_args()
    if not 1 <= args.page_size <= 1000 or not 0 <= args.lookback_hours <= 720:
        parser.error('Invalid page size or lookback interval')
    base = args.url or args.base or setting('LITELLM_API_URL') or setting('LITELLM_BASE_URL') or input('LiteLLM URL: ')
    fetch = client(base, args.ca, args.insecure)
    end = datetime.now(BJ).replace(microsecond=0)
    query_start = end - timedelta(hours=24 + args.lookback_hours)
    rows = collect(fetch, query_start, end, args.page_size)
    report = render(rows, end)
    path = args.out if args.out.suffix.lower() == '.html' else args.out / 'report.html'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding='utf-8')
    print(path.resolve())


if __name__ == '__main__':
    main()
