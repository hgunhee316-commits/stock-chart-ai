import json, os
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()

class AnalyzeReq(BaseModel):
    image: str = ""
    mime: str = "image/jpeg"
    manual_ticker: str = ""

def extract_chart_info(image_b64: str, mime: str, api_key: str) -> dict:
    prompt = """주식 차트 이미지를 보고 반드시 아래 JSON 객체 형식으로만 답하세요.
{"ticker": "야후파이낸스 티커", "name": "종목명", "summary": "캔들 추세, 지지/저항 가격대, 보조지표 핵심 3줄 요약"}
규칙:
- 한국 코스피 종목은 6자리코드.KS (예: 삼성전자 -> 005930.KS)
- 한국 코스닥 종목은 6자리코드.KQ (예: 에코프로비엠 -> 247540.KQ)
- 미국 주식/ETF는 영문 티커 그대로 (예: TQQQ, NVDA)"""
    url = "https:/" + f"/generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": mime, "data": image_b64}}]}],
        "generationConfig": {"responseMimeType": "application/json"}
    }
    res = requests.post(url, json=payload, timeout=30)
    if not res.ok:
        raise HTTPException(status_code=400, detail=f"Gemini API 오류: {res.text}")
    try:
        raw = res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(raw)
        return data[0] if isinstance(data, list) else data
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"AI 응답 파싱 실패: {e}")

def run_backtest(ticker: str) -> dict:
    if ticker.isdigit() and len(ticker) == 6:
        ticker += ".KS"
    try:
        df = yf.download(ticker, period="10y", progress=False, auto_adjust=True)
        if df.empty and ticker.endswith(".KS"):
            ticker = ticker[:-3] + ".KQ"
            df = yf.download(ticker, period="10y", progress=False, auto_adjust=True)
        elif df.empty and ticker.endswith(".KQ"):
            ticker = ticker[:-3] + ".KS"
            df = yf.download(ticker, period="10y", progress=False, auto_adjust=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"주가 조회 오류({ticker}): {e}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"])
    if df.empty or len(df) < 100:
        raise HTTPException(status_code=400, detail=f"티커({ticker})의 과거 주가 데이터가 부족합니다. 티커를 직접 입력해 주세요.")

    c = df["Close"].astype(float)
    v = df["Volume"].fillna(0).astype(float)
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    macd_hist = (macd - macd.ewm(span=9).mean()) / (c + 1e-9)

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / (loss + 1e-9)))

    std20 = c.rolling(20).std()
    bb_pct = (c - (ma20 - 2 * std20)) / (4 * std20 + 1e-9)
    vol_ratio = v / (v.rolling(20).mean() + 1e-9)
    ret_5d = c.pct_change(5)

    feat = pd.DataFrame({
        "ma20": c / ma20 - 1, "ma60": c / ma60 - 1, "macd": macd_hist,
        "rsi": rsi, "bb": bb_pct, "vol": np.log1p(vol_ratio.clip(lower=0)), "ret5": ret_5d
    }).replace([np.inf, -np.inf], np.nan).dropna()

    win = 15
    valid_idx = feat.index[win:]
    if len(valid_idx) <= 25:
        raise HTTPException(status_code=400, detail=f"티커({ticker})의 유효 거래일 수가 부족합니다.")

    z_feat = (feat.loc[valid_idx] - feat.loc[valid_idx].mean()) / (feat.loc[valid_idx].std() + 1e-9)
    close_arr = c.loc[feat.index].values
    shapes = np.array([(close_arr[i - win + 1 : i + 1] / (close_arr[i - win + 1] + 1e-9) - 1) for i in range(win, len(close_arr))])
    shapes = (shapes - shapes.mean(axis=1, keepdims=True)) / (shapes.std(axis=1, keepdims=True) + 1e-9)

    total_dist = np.linalg.norm(z_feat.values - z_feat.values[-1], axis=1) + (np.linalg.norm(shapes - shapes[-1], axis=1) / np.sqrt(win)) * 2.0
    horizons = [5, 10, 20]
    fut_rets = {h: c.pct_change(h).shift(-h).reindex(valid_idx).values for h in horizons}

    picked = []
    for idx in np.argsort(total_dist[:-20]):
        if not np.isnan(fut_rets[20][idx]) and all(abs(idx - p) >= 5 for p in picked):
            picked.append(idx)
        if len(picked) == 50:
            break
    if not picked:
        raise HTTPException(status_code=400, detail="비교 가능한 과거 구간을 찾지 못했습니다.")

    cur = feat.iloc[-1]
    stats = []
    for h in horizons:
        r = np.nan_to_num(fut_rets[h][picked], nan=0.0)
        stats.append({
            "days": h,
            "prob": round(float((r > 0).mean() * 100), 1),
            "mean": round(float(r.mean() * 100), 2),
            "median": round(float(np.median(r) * 100), 2)
        })

    top5 = [
        {"date": valid_idx[i].strftime("%Y-%m-%d"), "d5": round(float(np.nan_to_num(fut_rets[5][i])*100), 1), "d20": round(float(np.nan_to_num(fut_rets[20][i])*100), 1)}
        for i in picked[:5]
    ]

    return {
        "resolved_ticker": ticker,
        "last_date": valid_idx[-1].strftime("%Y-%m-%d"),
        "last_price": round(float(c.loc[valid_idx[-1]]), 2),
        "indicators": {
            "rsi": round(float(cur["rsi"]), 1),
            "bb": round(float(cur["bb"] * 100), 1),
            "ma20": round(float(cur["ma20"] * 100), 1),
            "vol": round(float(np.expm1(cur["vol"])), 2)
        },
        "stats": stats,
        "top5": top5
    }

@app.post("/analyze")
def analyze(req: AnalyzeReq):
    try:
        manual = req.manual_ticker.strip().upper()
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        info = {"ticker": manual, "name": manual, "summary": "직접 입력한 티커로 백테스팅을 실행했습니다."}

        if req.image:
            if not api_key and not manual:
                raise HTTPException(status_code=500, detail="서버에 GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")
            if api_key:
                try:
                    info = extract_chart_info(req.image, req.mime, api_key)
                except HTTPException:
                    if not manual:
                        raise

        ticker = manual or str(info.get("ticker", "")).strip().upper()
        if not ticker:
            raise HTTPException(status_code=400, detail="차트에서 종목을 인식하지 못했습니다. 티커를 직접 입력해 주세요.")
        if manual:
            info["ticker"] = manual
        bt = run_backtest(ticker)
        return {"ai": info, "backtest": bt}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"서버 오류({type(e).__name__}): {e}")

HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="mobile-web-app-capable" content="yes">
  <title>AI 차트 백테스터</title>
  <style>
    body { font-family: -apple-system, sans-serif; background: #0f1115; color: #f1f5f9; margin: 0; padding: 16px; }
    .wrap { max-width: 480px; margin: 0 auto; }
    h2 { font-size: 20px; margin: 4px 0 14px; }
    .upload { display: block; background: #1e293b; border: 2px dashed #3b82f6; border-radius: 12px; padding: 24px 12px; text-align: center; cursor: pointer; font-weight: 600; }
    #preview { width: 100%; max-height: 240px; object-fit: contain; display: none; margin-top: 12px; border-radius: 8px; }
    input { width: 100%; box-sizing: border-box; margin-top: 10px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #fff; font-size: 14px; }
    button { width: 100%; margin-top: 10px; padding: 14px; border-radius: 10px; border: none; background: #2563eb; color: #fff; font-size: 16px; font-weight: 700; cursor: pointer; }
    button:disabled { background: #334155; }
    .card { background: #181c23; border-radius: 12px; padding: 16px; margin-top: 14px; border: 1px solid #262c36; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
    .box { background: #0f1115; padding: 10px 6px; border-radius: 8px; text-align: center; }
    .prob { font-size: 20px; font-weight: 800; margin: 4px 0; }
    .up { color: #f87171; } .dn { color: #60a5fa; }
    .muted { color: #94a3b8; font-size: 12px; }
    pre { white-space: pre-wrap; font-family: inherit; font-size: 14px; line-height: 1.5; margin: 6px 0 0; }
  </style>
</head>
<body>
<div class="wrap">
  <h2>📈 AI 차트 종합 백테스터</h2>
  <label class="upload">
    📸 차트 캡처 사진 선택 (갤러리)
    <input type="file" id="fileInput" accept="image/*" hidden>
    <img id="preview">
  </label>
  <input type="text" id="tickerInput" placeholder="종목 자동인식 (직접 입력 시 예: 005930.KS, TQQQ)">
  <button id="runBtn" onclick="run()">상승 확률 백테스팅 실행</button>
  <div id="output"></div>
</div>
<script>
  let imgB64 = "";
  fileInput.onchange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        const scale = Math.min(1, 1280 / img.width);
        canvas.width = img.width * scale;
        canvas.height = img.height * scale;
        canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
        imgB64 = dataUrl.split(",")[1];
        preview.src = dataUrl;
        preview.style.display = "block";
      };
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  };

  async function run() {
    if (!imgB64 && !tickerInput.value.trim()) return alert("차트 캡처 이미지를 선택하거나 티커를 직접 입력하세요.");
    runBtn.disabled = true;
    runBtn.textContent = "종목 인식 및 10년 데이터 분석 중...";
    output.innerHTML = "";
    try {
      const res = await fetch("/analyze", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ image: imgB64, mime: "image/jpeg", manual_ticker: tickerInput.value })
      });
      const rawText = await res.text();
      let data;
      try { data = JSON.parse(rawText); } catch { throw new Error(rawText.slice(0, 200)); }
      if (!res.ok) throw new Error(data.detail || "분석 실패");

      const { ai, backtest: bt } = data;
      const cards = bt.stats.map(s => {
        const cls = s.prob >= 55 ? "up" : (s.prob <= 45 ? "dn" : "");
        return `<div class="box"><div class="muted">${s.days}거래일 후</div><div class="prob ${cls}">${s.prob}%</div><div class="muted">평균 ${s.mean > 0 ? "+" : ""}${s.mean}%</div></div>`;
      }).join("");
      const top5Html = bt.top5.map(t => `<div>• ${t.date} : 5일후 <b>${t.d5 > 0 ? "+" : ""}${t.d5}%</b> / 20일후 <b>${t.d20 > 0 ? "+" : ""}${t.d20}%</b></div>`).join("");
      output.innerHTML = `
        <div class="card">
          <div><b>${ai.name}</b> <span class="muted">(${bt.resolved_ticker} · ${bt.last_date} 종가 ${bt.last_price.toLocaleString()})</span></div>
          <div class="grid">${cards}</div>
          <div class="muted" style="margin-top:10px">RSI ${bt.indicators.rsi} · 볼린저 ${bt.indicators.bb}% · 20일이격 ${bt.indicators.ma20}% · 거래량 ${bt.indicators.vol}배</div>
        </div>
        <div class="card"><b>📊 과거 최유사 차트·지표 TOP 5</b><div style="font-size:13px;margin-top:6px;line-height:1.6">${top5Html}</div></div>
        <div class="card"><b>🤖 AI 차트 패턴 요약</b><pre>${ai.summary}</pre></div>`;
    } catch (err) {
      output.innerHTML = `<div class="card" style="color:#f87171">오류: ${err.message}</div>`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "상승 확률 백테스팅 실행";
    }
  }
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
