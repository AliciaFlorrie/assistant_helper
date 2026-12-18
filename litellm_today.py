"""Fetch today's LiteLLM metrics and print one pandas DataFrame."""
import argparse
import getpass
import json
import math
import os
import ssl
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

import pandas as pd

UTC = timezone.utc
BJ = timezone(timedelta(hours=8))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def client(base, ca):
    base = base.strip().rstrip('/')
    for suffix in ('/docs', '/openapi.json', '/v1'):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    u = urlsplit(base)
    if u.scheme != 'https' or not u.hostname or u.username or u.query or u.fragment:
        raise ValueError('请提供 HTTPS 代理根地址，保留网关前缀')
    key = os.getenv('LITELLM_API_KEY') or getpass.getpass('LiteLLM Key（隐藏输入）: ').strip()
    if not key:
        raise ValueError('缺少 Key')
    opener = build_opener(NoRedirect(), HTTPSHandler(context=ssl.create_default_context(cafile=ca)))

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
        return None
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
            return None
    # Prefer explicit TTFT fields with known units.
    for source in (row, meta):
        if not isinstance(source, dict):
            continue
        for name, scale in [('ttft_ms', 1000), ('time_to_first_token_ms', 1000),
                            ('ttft_seconds', 1), ('time_to_first_token_seconds', 1),
                            ('ttft_s', 1), ('time_to_first_token_s', 1)]:
            value = source.get(name)
            if number(value):
                return float(value / scale)
    if not row.get('completionStartTime') or not row.get('endTime'):
        return None
    try:
        first = timestamp(row['completionStartTime'])
        end = timestamp(row['endTime'])
    except (ValueError, TypeError, OverflowError):
        return None
    if first == end:
        return None
    if not start < first < end:
        return None
    return (first - start).total_seconds()


def normalize(row):
    start = timestamp(row['startTime'])
    tokens = row.get('total_tokens')
    return start, tokens if number(tokens) else None, first_token(row, start)


def collect(fetch, start, end, size):
    # When the total is capped, keep fetching until an empty page.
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


def summarize(rows):
    counts, amounts = Counter(), Counter()
    waits = []
    tokens_complete = True
    for start, tokens, ttft in rows:
        minute = start.replace(second=0, microsecond=0)
        counts[minute] += 1
        if tokens is None:
            tokens_complete = False
        else:
            amounts[minute] += tokens
        if ttft is not None:
            waits.append(ttft)

    # Preserve the V3 nearest-rank definition and exclude missing TTFT samples.
    waits.sort()

    def percentile(p):
        if not waits:
            return pd.NA
        rank = (len(waits) * p + 99) // 100
        return round(waits[rank - 1], 6)

    return pd.DataFrame([{
        'today_requests': len(rows),
        'today_total_tokens': sum(amounts.values()) if tokens_complete else pd.NA,
        'peak_rpm': max(counts.values(), default=0),
        'peak_tpm': max(amounts.values(), default=0) if tokens_complete else pd.NA,
        'ttft_p50_s': percentile(50),
        'ttft_p95_s': percentile(95),
    }])


def today_metrics(url, ca=None, page_size=200):
    if not 1 <= page_size <= 1000:
        raise ValueError('page_size must be between 1 and 1000')
    fetch = client(url, ca)
    # Freeze the Beijing time window before fetching the first page.
    end = datetime.now(BJ).replace(microsecond=0)
    start = end.replace(hour=0, minute=0, second=0)
    return summarize(collect(fetch, start, end, page_size))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', nargs='?', default=os.getenv('LITELLM_BASE_URL'))
    parser.add_argument('--ca', help='Path to the corporate CA certificate in PEM format')
    parser.add_argument('--page-size', type=int, default=200)
    args = parser.parse_args()
    df = today_metrics(args.url or input('LiteLLM HTTPS URL: '), args.ca, args.page_size)
    print(df.to_string(index=False))
