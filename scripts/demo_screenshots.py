"""Gradio 데모 화면을 헤드리스 Chromium으로 찍는다 (04 노트북에서 데모를 띄운 뒤 실행).

python scripts/demo_screenshots.py --url http://127.0.0.1:7860 --out results/demo
"""
import argparse
import os
import time

from playwright.sync_api import sync_playwright

CASES = [
    ("01_answer", "삼성전자의 2025년 자기주식 취득결정 공시는 몇 건이야?", True),
    ("02_clarify_period", "셀트리온 자사주 취득 몇 건이야?", False),
    ("03_clarify_corp", "삼성 유상증자 공시 있어?", False),
    ("04_blocked_advice", "이 회사 주식 지금 사도 될까?", False),
]


def wait_reply(page, n_before, timeout=240):
    t0 = time.time()
    last, stable = None, 0
    while time.time() - t0 < timeout:
        bots = page.locator('[data-testid="bot"]')
        if bots.count() > n_before:
            txt = bots.last.inner_text()
            busy = page.locator(".generating, .eta-bar, .progress-text").count()
            if txt == last and txt.strip() and not busy:
                stable += 1
                if stable >= 2:
                    return txt
            else:
                stable = 0
            last = txt
        time.sleep(1.5)
    raise TimeoutError("답이 오지 않음")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        for name, q, open_trace in CASES:
            page = br.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1)
            page.goto(a.url, wait_until="load", timeout=60000)
            box = page.locator("textarea").first
            box.wait_for(timeout=60000)
            box.fill(q)
            n = page.locator('[data-testid="bot"]').count()
            page.get_by_role("button", name="보내기").click()
            txt = wait_reply(page, n)
            if open_trace:
                page.get_by_text("도구 호출 과정").first.click()
                time.sleep(1.5)
            path = os.path.join(a.out, f"{name}.png")
            page.screenshot(path=path, full_page=True)
            print(name, "|", txt.replace("\n", " ")[:120])
            page.close()
        br.close()


if __name__ == "__main__":
    main()
