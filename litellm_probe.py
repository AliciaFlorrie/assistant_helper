"""Python 3.9+，只读探测 LiteLLM。默认查询最近一小时 UTC，最多读取一页。"""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from getpass import getpass
import json
import os
from statistics import mean
from urllib.parse import urlsplit

import ssl
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def metadata(row):
    value = row.get("metadata")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def report(rows):
    print("样本日志数", len(rows))
    if not rows:
        print("当前时间段没有可见记录，可扩大 --hours 或检查账号范围。")
        return
    print("日志字段", sorted(set().union(*(r.keys() for r in rows))))
    print("metadata 字段", sorted(set().union(*(metadata(r).keys() for r in rows))))
    for field in ("created_at", "startTime", "endTime", "status", "model_group", "model_id"):
        print(field, "有值行数", sum(r.get(field) not in (None, "") for r in rows))
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "spend", "request_duration_ms"):
        values = [r[field] for r in rows if type(r.get(field)) in (int, float)]
        if values:
            label, value = ("平均毫秒", mean(values)) if field == "request_duration_ms" else ("合计", sum(values))
            print(field, label, round(value, 6), "有效行数", len(values))
    aliases = set()
    models = Counter()
    speeds = []
    for r in rows:
        alias = metadata(r).get("user_api_key_alias")
        if isinstance(alias, str) and alias:
            aliases.add(alias)
        model = r.get("model_group") or r.get("model")
        if isinstance(model, str):
            models[model] += 1
        tokens, ms = r.get("total_tokens"), r.get("request_duration_ms")
        if type(tokens) in (int, float) and type(ms) in (int, float) and ms > 0:
            speeds.append(tokens * 1000 / ms)
    print("可见非空 Key 别名去重数", len(aliases))
    print("模型请求数 Top 10", models.most_common(10))
    if speeds:
        print("全样本逐请求平均 TPS", round(mean(speeds), 2), "有效行数", len(speeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="LiteLLM 代理根 URL，保留网关前缀")
    parser.add_argument("--hours", type=int, default=1, choices=range(1, 169), metavar="1-168")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    for suffix in ("/docs", "/openapi.json", "/v1"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    url = urlsplit(base)
    if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
        parser.error("请填写 HTTPS 根 URL，去掉查询参数和 Swagger 的 # 片段")
    key = os.getenv("LITELLM_API_KEY") or getpass("LiteLLM Key（输入隐藏）: ").strip()
    if not key:
        parser.error("需要 Key")

    def get(path, params=None):
        try:
            target = base + path + ("?" + urlencode(params) if params else "")
            req = Request(target, headers={"Authorization": "Bearer " + key})
            with build_opener(NoRedirect).open(req, timeout=25) as response:
                print(path, "HTTP", response.status)
                return json.load(response)
        except HTTPError as exc:
            print(path, "HTTP", exc.code)
            print({401: "检查 Key", 403: "检查日志权限或网关策略", 404: "检查代理前缀和路由",
                   422: "检查 Swagger 要求的查询参数"}.get(exc.code, "检查网关或服务状态"))
        except URLError as exc:
            if not isinstance(exc.reason, ssl.SSLError):
                print(type(exc.reason).__name__)
                return
            print("证书校验失败，可用 SSL_CERT_FILE 指向公司 CA 文件")
        except ValueError:
            print("响应不是 JSON，请检查是否跳转到登录页")
        except OSError as exc:
            print(type(exc).__name__)

    spec = get("/openapi.json")
    if isinstance(spec, dict):
        print("OpenAPI info.version", spec.get("info", {}).get("version"))
        print("Swagger 声明的候选 GET 接口（权限待验证）")
        for path, methods in sorted(spec.get("paths", {}).items()):
            if "get" in methods and any(s in path for s in ("spend", "activity", "metrics", "analytics", "usage")):
                print(path)
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=args.hours)
    fmt = "%Y-%m-%d %H:%M:%S"
    print("请求时间参数按 UTC 生成", start.strftime(fmt), end.strftime(fmt))
    result = get("/spend/logs/v2", {"start_date": start.strftime(fmt), "end_date": end.strftime(fmt),
                                    "page": 1, "page_size": 100})
    if isinstance(result, dict):
        print("响应字段", sorted(result))
        print("接口报告 total", result.get("total"), "total_is_capped", result.get("total_is_capped"))
        rows = result.get("data")
        if isinstance(rows, list) and all(isinstance(r, dict) for r in rows):
            report(rows)
        else:
            print("未识别 data 列表，请核对 Swagger 响应结构")


if __name__ == "__main__":
    main()
