import json, os, time
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()
_BENCH_CACHE = {}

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

def get_benchmark_ret20(is_kr: bool) -> pd.Series:
    sym = "^KS11" if is_kr else "QQQ"
    now = time.time()
    if sym in _BENCH_CACHE and now - _BENCH_CACHE[sym][0] < 3600:
        return _BENCH_CACHE[sym][1]
    try:
        bdf = yf.download(sym, period="10y", progress=False, auto_adjust=True)
        if isinstance(bdf.columns, pd.MultiIndex):
            bdf.columns = bdf.columns.get_level_values(0)
        s = bdf["Close"].astype(float).pct_change(20).fillna(0.0)
        _BENCH_CACHE[sym] = (now, s)
        return s
    except Exception:
        return pd.Series(dtype=float)

def _std_mat(arr: np.ndarray) -> np.ndarray:
    return (arr - arr.mean(axis=0, keepdims=True)) / (arr.std(axis=0, keepdims=True) + 1e-9)

def _pairwise_d2(mat: np.ndarray) -> np.ndarray:
    sq = np.sum(mat ** 2, axis=1, keepdims=True)
    return np.maximum(0.0, sq + sq.T - 2.0 * (mat @ mat.T))

def _predict_day(dist_row: np.ndarray, t: int, y_arr: np.ndarray, top_k: int = 35):
    max_j = t - 20
    if max_j < 10:
        return None
    d_sub = dist_row[:max_j]
    picked = []
    for j in np.argsort(d_sub):
        if all(abs(int(j) - p) >= 5 for p in picked):
            picked.append(int(j))
        if len(picked) == top_k:
            break
    if len(picked) < 5:
        return None
    p_arr = np.array(picked)
    w = 1.0 / (d_sub[p_arr] + 1e-4)
    w /= w.sum()
    y_sub = y_arr[p_arr]
    prob = float(np.sum(w * (y_sub > 0)))
    exp_ret = float(np.sum(w * y_sub))
    return prob, exp_ret, p_arr, w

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
    if df.empty or len(df) < 180:
        raise HTTPException(status_code=400, detail=f"티커({ticker})의 과거 데이터가 부족합니다(최소 1년 이상 필요).")

    c = df["Close"].astype(float)
    o = df["Open"].fillna(c).astype(float)
    h = df["High"].fillna(c).astype(float)
    l = df["Low"].fillna(c).astype(float)
    v = df["Volume"].fillna(0).astype(float)

    # 1. 시장 국면 + 추세 + 캔들 꼬리 + 수급 피처 구성
    ma20, ma60, ma200 = c.rolling(20).mean(), c.rolling(60).mean(), c.rolling(200, min_periods=60).mean()
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean() / (c + 1e-9)

    is_kr = ticker.endswith(".KS") or ticker.endswith(".KQ")
    mkt_s = get_benchmark_ret20(is_kr)
    mkt_ret20 = mkt_s.reindex(df.index).ffill().fillna(0.0) if not mkt_s.empty else pd.Series(0.0, index=df.index)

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
    ret5 = c.pct_change(5)

    hl_span = (h - l) + 1e-9
    upper_wick = (h - np.maximum(o, c)) / hl_span
    lower_wick = (np.minimum(o, c) - l) / hl_span
    close_pos = (c - l) / hl_span

    feat = pd.DataFrame({
        "ma200": c / ma200 - 1, "atr": atr_pct, "mkt": mkt_ret20,
        "ma20": c / ma20 - 1, "ma60": c / ma60 - 1, "macd": macd_hist,
        "rsi": rsi, "bb": bb_pct, "vol": np.log1p(vol_ratio.clip(lower=0)),
        "ret5": ret5, "uwick": upper_wick, "lwick": lower_wick, "cpos": close_pos
    }).replace([np.inf, -np.inf], np.nan).dropna()

    win = 15
    valid_idx = feat.index[win:]
    M = len(valid_idx)
    if M < 140:
        raise HTTPException(status_code=400, detail=f"티커({ticker})의 유효 거래일이 부족합니다.")

    # 2. 4개 블록별 쌍별 거리 행렬 사전 계산 (초고속 전진 분석용)
    f_sub = feat.loc[valid_idx]
    D2_reg = _pairwise_d2(_std_mat(f_sub[["ma200", "atr", "mkt"]].values))
    D2_trd = _pairwise_d2(_std_mat(f_sub[["ma20", "ma60", "macd"]].values))
    D2_cnd = _pairwise_d2(_std_mat(f_sub[["rsi", "bb", "vol", "ret5", "uwick", "lwick", "cpos"]].values))

    c_arr = c.loc[feat.index].values
    hl_arr = ((h - l) / (c + 1e-9)).loc[feat.index].values
    c_shapes = np.array([(c_arr[i - win + 1 : i + 1] / (c_arr[i - win + 1] + 1e-9) - 1) for i in range(win, len(c_arr))])
    c_shapes = (c_shapes - c_shapes.mean(axis=1, keepdims=True)) / (c_shapes.std(axis=1, keepdims=True) + 1e-9)
    hl_shapes = _std_mat(np.array([hl_arr[i - win + 1 : i + 1] for i in range(win, len(hl_arr))]))
    shape_mat = np.hstack([c_shapes, hl_shapes * 0.5]) / np.sqrt(win)
    D2_shp = _pairwise_d2(shape_mat)

    horizons = [5, 10, 20]
    fut_rets = {hz: c.pct_change(hz).shift(-hz).reindex(valid_idx).values for hz in horizons}
    y20 = fut_rets[20]

    # 3. 학습 구간(앞선 70%)에서 가중치 조합 반복 시뮬레이션 -> 최적 가중치 자동 탐색
    min_hist = max(60, int(M * 0.20))
    split_idx = max(min_hist + 30, int(M * 0.70))
    train_days = [t for t in range(min_hist, split_idx, 3) if not np.isnan(y20[t])]

    weight_grid = [
        (w_r, w_t, w_c, w_s)
        for w_r in (0.5, 1.5, 2.5)
        for w_t in (0.5, 1.5)
        for w_c in (0.5, 1.5)
        for w_s in (1.0, 2.5, 4.0)
    ]

    best_weights = (1.5, 1.0, 1.0, 2.5)
    best_brier = 999.0

    for w_r, w_t, w_c, w_s in weight_grid:
        D = np.sqrt(w_r * D2_reg + w_t * D2_trd + w_c * D2_cnd + w_s * D2_shp)
        sq_errs = []
        for t in train_days:
            out = _predict_day(D[t], t, y20, top_k=30)
            if out is not None:
                actual = 1.0 if y20[t] > 0 else 0.0
                sq_errs.append((out[0] - actual) ** 2)
        if sq_errs:
            brier = float(np.mean(sq_errs))
            if brier < best_brier:
                best_brier = brier
                best_weights = (w_r, w_t, w_c, w_s)

    # 4. 최적 가중치로 최근 30%(약 3년) 블라인드 구간 실제 적중률 검증
    w_r, w_t, w_c, w_s = best_weights
    D_opt = np.sqrt(w_r * D2_reg + w_t * D2_trd + w_c * D2_cnd + w_s * D2_shp)

    blind_records = []
    for t in range(split_idx, M - 20):
        if np.isnan(y20[t]):
            continue
        out = _predict_day(D_opt[t], t, y20, top_k=35)
        if out is not None:
            prob, _, _, _ = out
            actual_up = y20[t] > 0
            blind_records.append((prob, actual_up, float(y20[t])))

    overall_acc = round(float(np.mean([(p >= 0.5) == a for p, a, _ in blind_records]) * 100), 1) if blind_records else 0.0
    hi_up = [(p, a, r) for p, a, r in blind_records if p >= 0.60]
    hi_up_acc = round(float(np.mean([a for _, a, _ in hi_up]) * 100), 1) if hi_up else None
    hi_dn = [(p, a, r) for p, a, r in blind_records if p <= 0.40]
    hi_dn_acc = round(float(np.mean([not a for _, a, _ in hi_dn]) * 100), 1) if hi_dn else None

    # 5. 오늘(M - 1) 기준 5일/10일/20일 상승 확률 산출
    today = M - 1
    stats = []
    top_indices, top_weights = np.array([], dtype=int), np.array([])
    for hz in horizons:
        out = _predict_day(D_opt[today], today, fut_rets[hz], top_k=35)
        if out is None:
            raise HTTPException(status_code=400, detail="비교 가능한 과거 유사 구간을 찾지 못했습니다.")
        prob, exp_ret, p_arr, w_arr = out
        if hz == 20:
            top_indices, top_weights = p_arr, w_arr
        stats.append({
            "days": hz,
            "prob": round(prob * 100, 1),
            "mean": round(exp_ret * 100, 2)
        })

    top5 = [
        {
            "date": valid_idx[i].strftime("%Y-%m-%d"),
            "d5": round(float(np.nan_to_num(fut_rets[5][i]) * 100), 1),
            "d20": round(float(np.nan_to_num(fut_rets[20][i]) * 100), 1)
        }
        for i in top_indices[:5]
    ]

    cur = feat.iloc[-1]
    w_sum = w_r + w_t + w_c + w_s
    return {
        "resolved_ticker": ticker,
        "last_date": valid_idx[-1].strftime("%Y-%m-%d"),
        "last_price": round(float(c.loc[valid_idx[-1]]), 2),
        "indicators": {
            "rsi": round(float(cur["rsi"]), 1),
            "bb": round(float(cur["bb"] * 100), 1),
            "ma20": round(float(cur["ma20"] * 100), 1),
            "ma200": round(float(cur["ma200"] * 100), 1),
            "vol": round(float(np.expm1(cur["vol"])), 2)
        },
        "validation": {
            "blind_days": len(blind_records),
            "overall_acc": overall_acc,
            "hi_up_acc": hi_up_acc,
            "hi_up_cnt": len(hi_up),
            "hi_dn_acc": hi_dn_acc,
            "hi_dn_cnt": len(hi_dn),
            "weights_pct": {
                "regime": round(w_r / w_sum * 100),
                "trend": round(w_t / w_sum * 100),
                "candle": round(w_c / w_sum * 100),
                "shape": round(w_s / w_sum * 100)
            }
        },
        "stats": stats,
        "top5": top5
    }

@app.post("/analyze")
def analyze(req: AnalyzeReq):
    try:
        manual = req.manual_ticker.strip().upper()
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        info = {"ticker": manual, "name": manual, "summary": "직접 입력한 티커로 전진 분석 백테스팅을 실행했습니다."}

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
  <title>AI 차트 자가학습 백테스터</title>
  <style>
    body { font-family: -apple-system, sans-serif; background: #0f1115; color: #f1f5f9; margin: 0; padding: 16px; }
    .wrap { max-width: 480px; margin: 0 auto; }
    h2 { font-size: 20px; margin: 4px 0 14px; }
    .upload { display: block; background: #1e293b; border: 2px dashed #3b82f6; border-radius: 12px; padding: 22px 12px; text-align: center; cursor: pointer; font-weight: 600; }
    #preview { width: 100%; max-height: 220px; object-fit: contain; display: none; margin-top: 12px; border-radius: 8px; }
    input { width: 100%; box-sizing: border-box; margin-top: 10px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #fff; font-size: 14px; }
    button { width: 100%; margin-top: 10px; padding: 14px; border-radius: 10px; border: none; background: #2563eb; color: #fff; font-size: 16px; font-weight: 700; cursor: pointer; }
    button:disabled { background: #334155; }
    .card { background: #181c23; border-radius: 12px; padding: 15px; margin-top: 12px; border: 1px solid #262c36; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
    .grid2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 8px; }
    .box { background: #0f1115; padding: 10px 6px; border-radius: 8px; text-align: center; }
    .prob { font-size: 20px; font-weight: 800; margin: 4px 0; }
    .up { color: #f87171; } .dn { color: #60a5fa; } .ok { color: #34d399; }
    .muted { color: #94a3b8; font-size: 12px; }
    pre { white-space: pre-wrap; font-family: inherit; font-size: 14px; line-height: 1.5; margin: 6px 0 0; }
  </style>
</head>
<body>
<div class="wrap">
  <h2>📈 AI 차트 자가학습 백테스터</h2>
  <label class="upload">
    📸 차트 캡처 선택 (또는 아래 티커만 입력)
    <input type="file" id="fileInput" accept="image/*" hidden>
    <img id="preview">
  </label>
  <input type="text" id="tickerInput" placeholder="티커 입력 (예: 005930.KS, TQQQ)">
  <button id="runBtn" onclick="run()">자가학습 백테스팅 & 적중률 검증</button>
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
    if (!imgB64 && !tickerInput.value.trim()) return alert("차트 캡처 이미지를 선택하거나 티커를 입력하세요.");
    runBtn.disabled = true;
    runBtn.textContent = "과거 10년 반복 학습 및 블라인드 검증 중...";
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
      const v = bt.validation;
      const w = v.weights_pct;

      const cards = bt.stats.map(s => {
        const cls = s.prob >= 60 ? "up" : (s.prob <= 40 ? "dn" : "");
        return `<div class="box"><div class="muted">${s.days}거래일 후</div><div class="prob ${cls}">${s.prob}%</div><div class="muted">기대 ${s.mean > 0 ? "+" : ""}${s.mean}%</div></div>`;
      }).join("");

      const hiUpText = v.hi_up_acc !== null ? `${v.hi_up_acc}% <span class="muted">(${v.hi_up_cnt}회)</span>` : `<span class="muted">표본없음</span>`;
      const hiDnText = v.hi_dn_acc !== null ? `${v.hi_dn_acc}% <span class="muted">(${v.hi_dn_cnt}회)</span>` : `<span class="muted">표본없음</span>`;
      const top5Html = bt.top5.map(t => `<div>• ${t.date} : 5일후 <b>${t.d5 > 0 ? "+" : ""}${t.d5}%</b> / 20일후 <b>${t.d20 > 0 ? "+" : ""}${t.d20}%</b></div>`).join("");

      output.innerHTML = `
        <div class="card">
          <div><b>${ai.name}</b> <span class="muted">(${bt.resolved_ticker} · ${bt.last_date} 종가 ${bt.last_price.toLocaleString()})</span></div>
          <div class="grid">${cards}</div>
          <div class="muted" style="margin-top:10px">RSI ${bt.indicators.rsi} · 볼린저 ${bt.indicators.bb}% · 20일이격 ${bt.indicators.ma20}% · 200일이격 ${bt.indicators.ma200}% · 거래량 ${bt.indicators.vol}배</div>
        </div>
        <div class="card">
          <b>🎯 최근 3년 블라인드 검증 성적표</b> <span class="muted">(20일 기준 · ${v.blind_days}거래일 테스트)</span>
          <div class="grid2">
            <div class="box"><div class="muted">전체 방향 적중률</div><div class="prob ok">${v.overall_acc}%</div></div>
            <div class="box"><div class="muted">상승 60%↑ 신호 적중</div><div class="prob up" style="font-size:18px">${hiUpText}</div></div>
          </div>
          <div class="muted" style="margin-top:8px">• 하락 신호(상승 40%↓) 실제 하락 적중률: <b>${hiDnText}</b></div>
          <div class="muted" style="margin-top:4px">• 자동 탐색된 최적 비중: 국면 ${w.regime}% · 추세 ${w.trend}% · 캔들/수급 ${w.candle}% · 차트모양 ${w.shape}%</div>
        </div>
        <div class="card"><b>📊 과거 최유사 차트·지표 TOP 5</b><div style="font-size:13px;margin-top:6px;line-height:1.6">${top5Html}</div></div>
        <div class="card"><b>🤖 AI 차트 패턴 요약</b><pre>${ai.summary}</pre></div>`;
    } catch (err) {
      output.innerHTML = `<div class="card" style="color:#f87171">오류: ${err.message}</div>`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "자가학습 백테스팅 & 적중률 검증";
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
