#!/usr/bin/env python3
"""openai_ttft_demo -- 对任意 OpenAI 兼容推理端点做"冷/热 TTFT 对比"演示.

剧本(适合向业务方展示前缀缓存的价值):
  A1: 文档A(长文档) + 问题1  → 冷读,首字等待 = 全量 prefill
  B1: 文档B + 问题1           → 冷读(此时 A 被挤出常驻缓存,落入缓存仓库)
  A2: 文档A + 问题2           → 热读!从缓存续读,首字显著变快  ★ 缓存复活时刻 ★
  B2: 文档B + 问题2           → 同样热读
最后打印对比表与加速倍数。

用法:
  python3 openai_ttft_demo.py --base-url http://127.0.0.1:8000 \
      --model qwen4-35b-a3b --api-key xxx [--tokens 40000]
依赖: 仅 Python3 标准库(流式 SSE 手写解析)。
"""

import argparse
import json
import os
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", "--url", dest="base_url",
                default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000"))
ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""), help="模型名,必填(或环境变量 OPENAI_MODEL)")
ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
ap.add_argument("--tokens", type=int, default=40000, help="每个文档的目标 token 量(中文约 4 字/token 估算)")
args = ap.parse_args()

if not args.model:
    print("--model 必填(或设置 OPENAI_MODEL)", file=sys.stderr)
    sys.exit(2)


def make_doc(tag: str, approx_tokens: int) -> str:
    """生成以 tag 为主题的确定性伪文档:结构化段落,不同文档前缀截然不同。"""
    header = (f"【{tag}技术白皮书】本文档是关于{tag}的完整技术规范。"
              f"版本号 V{abs(hash(tag)) % 900 + 100},密级:内部。"
              f"第一章 总则:{tag}系统由六个子系统构成。")
    paras = []
    n = max(60, approx_tokens // 100)
    for i in range(n):
        paras.append(
            f"第{i+1}节:在{tag}的设计中,子系统{i % 6 + 1}负责处理第{i}类数据流。"
            f"其核心指标包括吞吐{i % 97 + 3}、延迟{i % 89 + 11}毫秒、可用性{99 + i % 9}.{i % 10}九。"
            f"实现层面采用分层缓存与流水线并行,关键参数 K{i % 53} 的取值区间为 [{i % 17}, {i % 23 + 40}]。"
            f"特别地,当负载超过 {60 + i % 40}% 时应触发降级策略,优先保障 {tag}-模块{(i + 2) % 6 + 1}。"
        )
    return header + "\n".join(paras)


DOC_A = make_doc("星核反应堆", args.tokens)
DOC_B = make_doc("深海采矿平台", args.tokens)

QUESTIONS = {
    "A1": ("星核反应堆", DOC_A, "请用一句话概括这份文档的主题。"),
    "B1": ("深海采矿平台", DOC_B, "请用一句话概括这份文档的主题。"),
    "A2": ("星核反应堆", DOC_A, "文档中第37节提到的关键参数 K 是多少?它的取值区间是什么?"),
    "B2": ("深海采矿平台", DOC_B, "文档中当负载超过多少时应触发降级策略?优先保障哪个模块?"),
}


def _endpoint():
    """归一化 base URL:容忍带或不带 /v1 后缀(双写 /v1/v1 会 404)。"""
    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base + "/v1/chat/completions"


def ask_once(tag: str, doc: str, question: str):
    body = json.dumps({
        "model": args.model,
        "messages": [
            {"role": "system", "content": "你是严谨的技术文档助手,只依据文档回答。"},
            {"role": "user", "content": doc + "\n\n问题:" + question},
        ],
        "stream": True,
        "max_tokens": 220,
    }).encode()
    req = urllib.request.Request(
        _endpoint(), data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
    )
    t0 = time.time()
    ttft = None
    chunks = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                delta = json.loads(payload)["choices"][0]["delta"].get("content", "")
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if delta and ttft is None:
                ttft = time.time() - t0
            if delta:
                chunks.append(delta)
    return ttft, time.time() - t0, "".join(chunks)


def main():
    print(f"目标: {args.base_url}  模型: {args.model}  每文档约 {args.tokens} token\n")
    results = {}
    for key in ["A1", "B1", "A2", "B2"]:
        tag, doc, q = QUESTIONS[key]
        print(f"[{key}] 文档<{tag}>({len(doc)}字) 问题:{q[:24]}…", flush=True)
        ttft, total, text = ask_once(key, doc, q)
        results[key] = (ttft, total)
        if ttft is None:
            print("    ✗ 无输出(检查服务/认证)", flush=True)
            return 1
        print(f"    首字 {ttft:6.2f}s   全文 {total:6.2f}s   输出: {text[:60].strip()!r}", flush=True)

    print("\n================ 结果 ================")
    cold_a, cold_b = results["A1"][0], results["B1"][0]
    warm_a, warm_b = results["A2"][0], results["B2"][0]
    gain_a = cold_a / warm_a if warm_a else 0
    gain_b = cold_b / warm_b if warm_b else 0
    print(f"文档A 冷 {cold_a:.2f}s → 热 {warm_a:.2f}s  ({gain_a:.1f}x)")
    print(f"文档B 冷 {cold_b:.2f}s → 热 {warm_b:.2f}s  ({gain_b:.1f}x)")
    print("A2 即“缓存复活”时刻:会话被挤出后切回,从缓存仓库翻笔记续读。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
