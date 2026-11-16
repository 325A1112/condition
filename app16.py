import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import streamlit as st

# ページ設定
st.set_page_config(page_title="翌日のコンディション予測アプリ", layout="centered")
st.title("翌日のコンディション予測アプリ")

# 1. サンプルデータの生成とモデル学習
np.random.seed(42)
days = 60
sleep = np.random.uniform(4.5, 9.0, days)
steps = np.random.randint(1000, 15000, days)
caffeine = np.random.randint(0, 400, days)
pressure_diff = np.random.uniform(-15, 15, days)

score = np.clip(
    30
    + sleep * 6.5
    + (steps / 1000) * 1.2
    - (caffeine / 100) * 3.0
    + pressure_diff * 0.5
    + np.random.normal(0, 4, days),
    0,
    100,
)

features = ["睡眠時間(h)", "歩数(歩)", "カフェイン(mg)", "気圧変化(hPa)"]
df = pd.DataFrame({
    "睡眠時間(h)": np.round(sleep, 1),
    "歩数(歩)": steps,
    "カフェイン(mg)": caffeine,
    "気圧変化(hPa)": np.round(pressure_diff, 1),
    "翌日スコア": np.round(score, 1),
})

model = LinearRegression()
model.fit(df[features], df["翌日スコア"])

coef_df = pd.DataFrame({
    "項目": features,
    "1単位あたりのスコア変化(回帰係数)": np.round(model.coef_, 3),
})

# 2. 入力UI（スライダー）
col1, col2 = st.columns(2)

with col1:
  w_sleep = st.slider("睡眠時間 (時間)", 3.0, 12.0, 7.0, 0.5)
  w_steps = st.slider("歩数 (歩)", 0, 20000, 6000, 500)
  w_caffeine = st.slider("カフェイン (mg)", 0, 500, 80, 20)
  w_pressure = st.slider("気圧変化 (hPa)", -20.0, 20.0, 0.0, 1.0)

# 3. 予測計算と結果表示
input_df = pd.DataFrame(
    [[w_sleep, w_steps, w_caffeine, w_pressure]], columns=features
)
pred = float(np.clip(model.predict(input_df)[0], 0, 100))

if pred >= 80:
  status_color, bg_color = "#2e7d32", "#e8f5e9"
  message = "絶好調の予感！重要なタスクに集中できそうです。"
elif pred >= 60:
  status_color, bg_color = "#1565c0", "#e3f2fd"
  message = "まずまずのコンディションです。無理のないペースで進めましょう。"
else:
  status_color, bg_color = "#ef6c00", "#fff3e0"
  message = "少し疲れが出やすいかもしれません。早めに休むのがおすすめです。"

with col2:
  st.markdown(
      f"""
        <div style="border: 2px solid {status_color}; background-color: {bg_color}; padding: 20px; border-radius: 10px; margin-top: 10px;">
            <div style="font-size: 14px; color: #555;">翌日の予想コンディションスコア</div>
            <div style="font-size: 40px; font-weight: bold; color: {status_color}; margin: 8px 0;">
                {pred:.1f} <span style="font-size: 16px; font-weight: normal;">点 / 100点</span>
            </div>
            <div style="font-size: 14px; color: #222;">{message}</div>
        </div>
        """,
      unsafe_allow_html=True,
  )

# 4. 分析の詳細
st.divider()
st.subheader("分析の詳細")
st.markdown("**1. 各項目がスコアに与える影響度（回帰係数）**")
st.dataframe(coef_df, use_container_width=True)

st.markdown("**2. 学習に使用したデータ（先頭5日分）**")
st.dataframe(df.head(5), use_container_width=True)