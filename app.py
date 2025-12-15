import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import os



from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor

from deep_translator import GoogleTranslator

# --- 進階分析函式 ---
# (Helper functions like plot_feature_importance, analyze_divergence, plot_fourier will be here or follow)

@st.cache_data(ttl=3600, show_spinner=False)
def translate_text(text):
    if not text:
        return ""
    try:
        # 限制長度以免請求過長
        text = text[:1000] 
        return GoogleTranslator(source='auto', target='zh-TW').translate(text)
    except Exception:
        return text

import plotly.graph_objects as go

# 設定頁面配置
st.set_page_config(page_title="AI 股票預測系統", layout="wide")

# --- 簡易登入驗證 (Simple Authentication) ---
def check_password():
    """Returns `True` if the user had the correct password."""
    # 預設密碼設定 (你可以修改這裡)
    CORRECT_USER = "admin"
    CORRECT_PASSWORD = "12345"

    def password_entered():
        """Checks whether a password entered by the user is correct."""
        if st.session_state["username"] == CORRECT_USER and st.session_state["password"] == CORRECT_PASSWORD:
            st.session_state["password_correct"] = True
            # 不存儲密碼，刪除以策安全
            del st.session_state["password"]
            del st.session_state["username"]
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        # 尚未登入，顯示輸入框
        st.markdown("### 🔐 請先登入系統")
        st.text_input("帳號 (Username)", key="username")
        st.text_input("密碼 (Password)", type="password", on_change=password_entered, key="password")
        st.button("登入 Login", on_click=password_entered)
        return False
    
    elif not st.session_state["password_correct"]:
        # 密碼錯誤，允許重試
        st.markdown("### 🔐 請先登入系統")
        st.text_input("帳號 (Username)", key="username")
        st.text_input("密碼 (Password)", type="password", on_change=password_entered, key="password")
        st.error("😕 帳號或密碼錯誤")
        st.button("登入 Login", on_click=password_entered)
        return False
    else:
        # 登入成功
        return True

if not check_password():
    st.stop()


st.title("📈 AI 股票預測系統 (台灣股市)")
st.markdown("使用機器學習 (Random Forest) 進行股價預測")

# --- 側邊欄設定 ---
st.sidebar.header("參數設定")
stock_ticker = st.sidebar.text_input("股票 (Yahoo Finance 格式)", value="2330.TW")
start_date = st.sidebar.date_input("資料起始日期", datetime.date(2015, 1, 1))
n_estimators = st.sidebar.slider("模型複雜度 (決策樹數量)", min_value=10, max_value=200, value=100)
look_back_days = st.sidebar.slider("參考過去天數 (Look Back)", min_value=30, max_value=120, value=60)
training_epochs = n_estimators # 兼容舊變數名

st.sidebar.divider()
with st.sidebar.expander("📘 系統使用說明書 (Walkthrough)"):
    try:
        # 讀取即時同步的 Walkthrough 文件
        # 優先讀取相對路徑 (用於部署)，若無則讀取絕對路徑 (用於本地開發)
        walkthrough_path = "walkthrough.md"
        local_abs_path = "/Users/brianjiang/.gemini/antigravity/brain/498b58aa-b892-47b1-9e4f-fe96ce670e80/walkthrough.md"
        
        if not os.path.exists(walkthrough_path) and os.path.exists(local_abs_path):
            walkthrough_path = local_abs_path
            
        if os.path.exists(walkthrough_path):
            with open(walkthrough_path, "r", encoding="utf-8") as f:
                content = f.read()
            st.markdown(content)
        else:
            st.warning("找不到使用說明書 (walkthrough.md)")
    except Exception as e:
        st.error(f"讀取文件失敗: {e}")

run_button = st.sidebar.button("開始預測")

# --- 快取函式 ---
@st.cache_data
def fetch_data(ticker, start):
    end = datetime.datetime.now().strftime('%Y-%m-%d')
    # Use auto_adjust=True to handle splits/dividends if needed, or stick to defaults.
    # To match previous script simpler approach:
    df = yf.download(ticker, start=start, end=end)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def calculate_technical_indicators(df):
    df = df.copy()
    df['MA7'] = df['Close'].rolling(window=7).mean()
    df['MA21'] = df['Close'].rolling(window=21).mean()
    
    # MACD
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands
    df['20SD'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['MA21'] + (df['20SD'] * 2)
    df['Lower_Band'] = df['MA21'] - (df['20SD'] * 2)
    
    # Momentum
    df['Momentum'] = df['Close'] - df['Close'].shift(1)
    
    df.dropna(inplace=True)
    return df

def create_dataset(dataset, look_back=60):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i])
        y.append(dataset[i, 0]) 
    return np.array(X), np.array(y)

# --- 進階分析函式 ---
def plot_feature_importance(model, feature_names, look_back_days):
    importances = model.feature_importances_
    # features shape: (look_back * n_features)
    n_features = len(feature_names)
    feature_importance_avg = np.zeros(n_features)
    
    # 將每個時間點的 feature importance 加總平均
    for i in range(look_back_days):
        feature_importance_avg += importances[i*n_features : (i+1)*n_features]
    
    feature_importance_avg /= look_back_days
    # Normalize 讓總和為 1
    feature_importance_avg = feature_importance_avg / feature_importance_avg.sum()
    
    # 定義中文名稱對照表
    name_mapping = {
        'Close': '收盤價 (Close)',
        'MA7': '7日均線 (MA7)',
        'MA21': '21日均線 (MA21)',
        'MACD': 'MACD趨勢指標',
        'Upper_Band': '布林通道上緣 (壓力)',
        'Lower_Band': '布林通道下緣 (支撐)',
        'Momentum': 'Momentum動能'
    }
    
    chinese_labels = [name_mapping.get(name, name) for name in feature_names]
    
    fig = go.Figure(go.Bar(
        x=feature_importance_avg,
        y=chinese_labels,
        orientation='h',
        marker=dict(color='rgba(50, 171, 96, 0.6)', line=dict(color='rgba(50, 171, 96, 1.0)', width=1))
    ))
    fig.update_layout(title="AI 決策權重分析 (Feature Importance)", xaxis_title="重要性權重", yaxis={'categoryorder':'total ascending'})
    return fig

def analyze_divergence(y_true, y_pred, dates):
    # 避免除以 0
    with np.errstate(divide='ignore', invalid='ignore'):
        divergence = (y_true - y_pred) / y_true * 100
    
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dates, y=divergence, name='乖離率 (%)', marker_color='orange'))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(title='AI 預測乖離率 (%)', xaxis_title='日期', yaxis_title='乖離率 (%)')
    return fig

def plot_fourier(df, ticker):
    data_fft = df['Close'].values
    fft_vals = np.fft.fft(data_fft)
    
    # 這種簡單的濾波：只保留前 N 個低頻分量
    def low_pass_filter(fft_vals, n_components):
        fft_copy = np.copy(fft_vals)
        # 將高頻部分歸零
        fft_copy[n_components:-n_components] = 0
        return np.fft.ifft(fft_copy).real

    long_term_trend = low_pass_filter(fft_vals, 5)  # 極低頻 (大趨勢)
    mid_term_trend = low_pass_filter(fft_vals, 20)  # 中頻 (波段)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='原始股價 (含雜訊)', line=dict(color='lightgray', width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=mid_term_trend, mode='lines', name='中期波段', line=dict(color='orange', width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=long_term_trend, mode='lines', name='長期主趨勢', line=dict(color='blue', width=3)))
    
    fig.update_layout(title=f'{ticker} 股價趨勢解構 (Fourier Transform)', xaxis_title='日期', yaxis_title='價格')
    return fig

def fetch_stock_news(ticker):
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        return news
    except:
        return []

def generate_smart_commentary(stock_ticker, last_real, last_pred, diff_pct, feature_importance, trend_strength):
    # Determine market sentiment based on divergence
    sentiment = "平穩"
    action = "觀望"
    color = "gray"
    
    if diff_pct > 3:
        sentiment = "極度樂觀 (可能超漲)"
        action = "注意回調風險"
        color = "red"
    elif diff_pct > 1:
        sentiment = "偏向樂觀"
        action = "順勢操作"
        color = "orange"
    elif diff_pct < -3:
        sentiment = "極度悲觀 (可能超跌)"
        action = "尋找反彈機會"
        color = "green"
    elif diff_pct < -1:
        sentiment = "偏向保守"
        action = "謹慎持有"
        color = "blue"

    # Interpret main feature
    # feature_importance is a normalized array matching columns: 
    # ['Close', 'MA7', 'MA21', 'MACD', 'Upper_Band', 'Lower_Band', 'Momentum']
    feature_names = ['收盤價', 'MA7 (週線)', 'MA21 (月線)', 'MACD (趨勢)', '布林通道上緣', '布林通道下緣', 'Momentum (動能)']
    
    # Get top driving factor
    top_feature_idx = np.argmax(feature_importance)
    top_feature_name = feature_names[top_feature_idx]
    
    feature_desc = "短期波動"
    if "MA21" in top_feature_name or "MACD" in top_feature_name:
        feature_desc = "中長期趨勢"
    elif "Momentum" in top_feature_name or "MA7" in top_feature_name:
        feature_desc = "短期籌碼衝力"
    elif "布林" in top_feature_name:
        feature_desc = "股價波動區間"

    commentary = f"""
    ### 🤖 AI 投資顧問報告
    
    **1. 市場情緒解讀**
    目前實際股價為 **{last_real:.2f}**，AI 預測合理價格為 **{last_pred:.2f}**。
    乖離率為 **{diff_pct:.2f}%**，顯示市場情緒處於「**:{color}[{sentiment}]**」狀態。
    由於乖離率{abs(diff_pct):.2f}%，建議操作策略為：**{action}**。

    **2. AI 決策邏輯**
    AI 模型認為目前影響股價最關鍵的因素是「**{top_feature_name}**」。
    這代表目前的市場主要是受到 **{feature_desc}** 的驅動。
    
    **3. 綜合評估**
    請結合下方的新聞面進行判斷。若新聞多為利多且技術面顯示「超跌」，則反彈機率高；若利多出盡且「超漲」，則需提防賣壓。
    """
    return commentary

# --- 歷史重播功能函式 ---
import json

def save_analysis_snapshot(data):
    """將分析結果儲存為 JSON 檔案"""
    if not os.path.exists('history_data'):
        os.makedirs('history_data')
    
    # 使用時間戳記作為檔名 (需確保與 CSV 中的時間一致)
    filename = f"history_data/{data['timestamp_id'].replace(':', '-').replace(' ', '_')}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def load_analysis_snapshot(timestamp_id):
    """讀取歷史 JSON 檔案"""
    filename = f"history_data/{timestamp_id.replace(':', '-').replace(' ', '_')}.json"
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def render_analysis_dashboard(data):
    """渲染分析儀表板 (可重用於即時結果與歷史回顧)"""
    
    # 重建資料結構
    stock_ticker = data['ticker']
    last_real = data['last_real']
    last_pred = data['last_pred']
    diff = data['diff']
    diff_pct = data['diff_pct']
    
    # 預測圖表資料
    test_dates = data['prediction_chart']['dates']
    y_test_original = data['prediction_chart']['y_real']
    y_pred_original = data['prediction_chart']['y_pred']
    
    # 建立 Tabs
    tab1, tab2, tab3 = st.tabs(["🚀 預測結果", "🧠 AI 深度分析", "🌊 趨勢解構 (Fourier)"])
    
    # --- Tab 1: 預測結果 ---
    with tab1:
        st.subheader("AI 預測結果比較")
        st.caption("紅線 = AI 預測價格 | 藍線 = 實際市場價格。")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("最新實際價格", f"{last_real:.2f}")
        col2.metric("最新預測價格", f"{last_pred:.2f}", f"{diff:.2f} ({diff_pct:.2f}%)")
        
        # 繪製預測圖
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=test_dates, y=y_test_original, mode='lines', name='實際股價', line=dict(color='blue')))
        fig_pred.add_trace(go.Scatter(x=test_dates, y=y_pred_original, mode='lines', name='AI 預測股價', line=dict(color='red', width=2)))
        fig_pred.update_layout(title=f'{stock_ticker} 價格預測', xaxis_title='日期', yaxis_title='價格 (TWD)')
        st.plotly_chart(fig_pred, use_container_width=True)
        
        # AI 總結報告
        st.markdown("### 🤖 AI 投資總結")
        trend_str = "上漲" if diff > 0 else "下跌"
        strength = "強烈" if abs(diff_pct) > 2 else "溫和"
        st.info(f"根據模型分析，當時 AI 預測**{trend_str}**趨勢。差異為 **{diff_pct:.2f}%**。")

    # --- Tab 2: AI 深度分析 ---
    with tab2:
        st.subheader("1. AI 綜合評估報告")
        st.markdown(data['commentary'])
        
        st.divider()
        st.subheader("2. 影響力分析 (Feature Importance)")
        # 重繪 Feature Importance
        # 需要 dummy model object 或是修改 plot_feature_importance 接受數值
        # 這裡為了簡單，我們直接用 plotly 畫，不依賴原始 function
        feat_names = data['feature_importance']['names']
        feat_values = data['feature_importance']['values']
        
        # 重新映射中文名稱 (直接在這裡做，或保持 raw)
        name_mapping = {
            'Close': '收盤價 (Close)', 'MA7': '7日均線 (MA7)', 'MA21': '21日均線 (MA21)',
            'MACD': 'MACD趨勢指標', 'Upper_Band': '布林通道上緣 (壓力)', 
            'Lower_Band': '布林通道下緣 (支撐)', 'Momentum': 'Momentum動能'
        }
        chinese_labels = [name_mapping.get(n, n) for n in feat_names]
        
        fig_imp = go.Figure(go.Bar(
            x=feat_values, y=chinese_labels, orientation='h',
            marker=dict(color='rgba(50, 171, 96, 0.6)', line=dict(color='rgba(50, 171, 96, 1.0)', width=1))
        ))
        fig_imp.update_layout(title="AI 決策權重分析", xaxis_title="重要性權重", yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True)
        
        st.divider()
        st.subheader("3. 乖離率分析 (Divergence)")
        # 重繪 Divergence
        # 這裡需要計算 divergence series
        div_y_real = np.array(y_test_original)
        div_y_pred = np.array(y_pred_original)
        divergence = ((div_y_pred - div_y_real) / div_y_real) * 100
        colors = ['red' if val > 0 else 'green' for val in divergence]
        
        fig_div = go.Figure(go.Bar(x=test_dates, y=divergence, marker_color=colors))
        fig_div.update_layout(title="預測乖離率 (Divergence)", yaxis_title="乖離率 (%)")
        st.plotly_chart(fig_div, use_container_width=True)

        st.divider()
        st.subheader("4. 市場焦點新聞 (當時紀錄)")
        if data['news']:
            for item in data['news']:
                with st.expander(f"📰 {item['title_zh']}"):
                    st.markdown(f"**📌 內容解讀**:")
                    st.write(item.get('content_zh', ''))
                    st.divider()
                    st.caption(f"原文: {item['title_en']}")
                    st.write(f"發布: {item['pub_date']} | 來源: {item['publisher']}")
                    if item['link']:
                        st.markdown(f"🔗 [閱讀全文]({item['link']})")
        else:
            st.info("當時無儲存新聞紀錄。")

    # --- Tab 3: Fourier ---
    with tab3:
        st.subheader("市場趨勢解構 (Fourier Transform)")
        # 重建 DataFrame for Fourier
        hist_dates = data['historical_data']['dates']
        hist_close = data['historical_data']['close']
        df_hist = pd.DataFrame({'Close': hist_close}, index=pd.to_datetime(hist_dates))
        
        # 呼叫原始 plot_fourier
        fig_fft = plot_fourier(df_hist, stock_ticker)
        st.plotly_chart(fig_fft, use_container_width=True)
def manage_history():
    history_file = 'prediction_history.csv'
    
    st.divider()
    st.subheader("📝 歷史預測紀錄")
    
    if os.path.exists(history_file):
        try:
            history_df = pd.read_csv(history_file)
            
            # 兼容舊版欄位名稱：將 "股票代號" 改為 "股票"
            if '股票代號' in history_df.columns:
                history_df.rename(columns={'股票代號': '股票'}, inplace=True)
                
            # 顯示順序：最新的在最上面
            history_df_display = history_df.iloc[::-1].copy()
            # 重置 index
            history_df_display = history_df_display.reset_index(drop=True)
            
            # 新增單一 "選取" 欄位 (整合檢視與刪除)
            history_df_display.insert(0, "選取", False)

            st.caption("💡 提示：勾選單一項目可「回放」詳細紀錄；勾選多個項目可「批次刪除」。")
            
            # 使用 data_editor
            edited_df = st.data_editor(
                history_df_display,
                column_config={
                    "選取": st.column_config.CheckboxColumn("選取", help="勾選以檢視或刪除", default=False)
                },
                disabled=history_df.columns, # 禁止編輯其他欄位
                hide_index=True,
                use_container_width=True,
                key="history_editor"
            )
            
            # 找出被勾選的行
            selected_rows = edited_df[edited_df["選取"] == True]
            
            # --- 邏輯判斷 ---
            if len(selected_rows) == 1:
                # 單選：顯示回放
                selected_row = selected_rows.iloc[0]
                timestamp_id = selected_row['預測時間']
                
                st.divider()
                st.markdown(f"### 📅 回放紀錄：{timestamp_id}")
                snapshot_data = load_analysis_snapshot(timestamp_id)
                
                if snapshot_data:
                    render_analysis_dashboard(snapshot_data)
                else:
                    st.warning("⚠️ 查無此筆紀錄的詳細存檔 (可能是舊版紀錄或檔案已遺失)，無法回放圖表。")
            elif len(selected_rows) > 1:
                # 多選：提示批次模式
                st.info(f"ℹ️ 您已選取 {len(selected_rows)} 筆紀錄。切換為「批次處理模式」 (回放功能暫停)。")

            col1, col2 = st.columns([1, 4])
            with col1:
                # 刪除按鈕
                if st.button("🗑️ 刪除選取項目", type="primary" if len(selected_rows) > 0 else "secondary"):
                    if not selected_rows.empty:
                        # 刪除對應的 JSON 檔案
                        for _, row in selected_rows.iterrows():
                            ts = row['預測時間']
                            fname = f"history_data/{ts.replace(':', '-').replace(' ', '_')}.json"
                            if os.path.exists(fname):
                                os.remove(fname)

                        # 從原始 CSV data 中移除
                        timestamps_to_delete = selected_rows['預測時間'].tolist()
                        history_df_new = history_df[~history_df['預測時間'].isin(timestamps_to_delete)]
                        
                        history_df_new.to_csv(history_file, index=False)
                        st.success(f"已刪除 {len(selected_rows)} 筆紀錄！")
                        st.rerun()
                    else:
                        st.warning("請先勾選要刪除的項目")
            
            with col2:
                if st.button("🚨 清空所有紀錄"):
                    if st.button("確定要清空嗎？(再次點擊確認)"):
                        pass
                    import glob
                    files = glob.glob('history_data/*.json')
                    for f in files:
                        os.remove(f)
                    os.remove(history_file)
                    st.rerun()

        except Exception as e:
            st.error(f"讀取歷史紀錄失敗: {e}")
            import traceback
            st.text(traceback.format_exc())
            if st.button("強制重置紀錄檔"):
                os.remove(history_file)
                st.rerun()
    else:
        st.info("目前尚無歷史紀錄。")


# --- 主程式邏輯 ---
if run_button:
    try:
        st.toast("🚀 開始分析，即將為您運算...")
        with st.spinner(f"正在抓取 {stock_ticker} 資料..."):
            df = fetch_data(stock_ticker, start_date)
            
        if df.empty:
            st.error("找不到資料，請檢查股票代號是否正確。")
        else:
            st.success(f"成功抓取 {len(df)} 筆交易資料！")
            
            # --- 顯示原始資料圖表 ---
            st.subheader("1. 歷史股價走勢 (原始資料)")
            st.caption("這是目前抓取到的所有歷史數據，尚未進行預測。")
            fig_history = go.Figure()
            fig_history.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='收盤價'))
            st.plotly_chart(fig_history, use_container_width=True)

            # --- 資料處理與模型訓練 ---
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.markdown("### 📊 正在計算技術指標... (10%)")
            progress_bar.progress(10)
            df_tech = calculate_technical_indicators(df)
            
            status_text.markdown("### ⚙️ 正在前處理資料... (20%)")
            progress_bar.progress(20)
            
            feature_columns = ['Close', 'MA7', 'MA21', 'MACD', 'Upper_Band', 'Lower_Band', 'Momentum']
            data = df_tech[feature_columns].values
            
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)
            
            train_size = int(len(scaled_data) * 0.8)
            train_data = scaled_data[:train_size]
            
            # 使用 look_back_days 來確保測試集的第一個點有足夠的過去資料進行預測
            test_data = scaled_data[train_size - look_back_days:]
            
            X_train, y_train = create_dataset(train_data, look_back_days)
            X_test, y_test = create_dataset(test_data, look_back_days)
            
            # Random Forest 需要 2D input (samples, features*look_back)
            # Flatten X_train from (samples, look_back, features) to (samples, look_back*features)
            nsamples, nx, ny = X_train.shape
            X_train_reshaped = X_train.reshape((nsamples, nx*ny))
            
            nsamples_test, nx_test, ny_test = X_test.shape
            X_test_reshaped = X_test.reshape((nsamples_test, nx_test*ny_test))
            
            status_text.markdown("### 🤖 正在建立與訓練模型... (40% - 90%)")
            progress_bar.progress(40)
            
            # 建立模型 (Random Forest)
            model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
            model.fit(X_train_reshaped, y_train)
            
            progress_bar.progress(90)
            status_text.markdown("### ✅ 訓練完成！正在進行預測... (100%)")
            st.toast("✅ 分析完成！")
            
            predictions = model.predict(X_test_reshaped)
            predictions = predictions.reshape(-1, 1) # Reshape for inverse_transform
            
            # 反正規化
            prediction_copies = np.repeat(predictions, scaled_data.shape[1], axis=-1)
            y_pred_original = scaler.inverse_transform(prediction_copies)[:, 0]
            
            y_test_reshaped = y_test.reshape(-1, 1)
            y_test_copies = np.repeat(y_test_reshaped, scaled_data.shape[1], axis=-1)
            y_test_original = scaler.inverse_transform(y_test_copies)[:, 0]
            
            progress_bar.progress(100)
            status_text.empty() # 清除進度文字
            
            # --- 準備資料結構以供渲染與儲存 ---
            timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            #計算 Feature Importance 數值 (用於儲存)
            importances = model.feature_importances_
            n_features = len(feature_columns)
            feature_importance_avg = np.zeros(n_features)
            for i in range(look_back_days):
                feature_importance_avg += importances[i*n_features : (i+1)*n_features]
            feature_importance_avg /= look_back_days
            feature_importance_avg = feature_importance_avg / feature_importance_avg.sum()

            # 計算指標
            last_real = float(y_test_original[-1])
            last_pred = float(y_pred_original[-1])
            diff = last_pred - last_real
            diff_pct = (diff / last_real) * 100
            
            # 生成解說
            commentary = generate_smart_commentary(stock_ticker, last_real, last_pred, diff_pct, feature_importance_avg, 0)
            
            # 抓取新聞 (並轉為 dict list)
            latest_news = fetch_stock_news(stock_ticker)
            news_data = []
            if latest_news:
                for item in latest_news[:5]:
                    news_content = item.get('content', item)
                    title_en = news_content.get('title', '無標題')
                    summary_en = news_content.get('summary', news_content.get('description', ''))
                    
                    title_zh = translate_text(title_en)
                    combined_text_en = f"{title_en}. {summary_en}"
                    content_zh = translate_text(combined_text_en)
                    
                    pub_date_str = news_content.get('pubDate', news_content.get('providerPublishTime', 'Unknown'))
                    try:
                        if isinstance(pub_date_str, str):
                            dt = datetime.datetime.fromisoformat(pub_date_str.replace('Z', '+00:00'))
                            pub_date = dt.strftime('%Y-%m-%d %H:%M')
                        elif isinstance(pub_date_str, (int, float)):
                            pub_date = datetime.datetime.fromtimestamp(pub_date_str).strftime('%Y-%m-%d %H:%M')
                        else:
                            pub_date = str(pub_date_str)
                    except:
                        pub_date = str(pub_date_str)
                        
                    publisher_info = news_content.get('provider', {})
                    publisher = publisher_info.get('displayName') if isinstance(publisher_info, dict) else 'Unknown'
                    
                    click_url = news_content.get('clickThroughUrl')
                    canonical_url = news_content.get('canonicalUrl')
                    link = None
                    if click_url and isinstance(click_url, dict):
                        link = click_url.get('url')
                    elif canonical_url and isinstance(canonical_url, dict):
                        link = canonical_url.get('url')
                    elif isinstance(click_url, str):
                        link = click_url
                        
                    news_data.append({
                        'title_en': title_en, 'title_zh': title_zh,
                        'content_zh': content_zh, 'pub_date': pub_date,
                        'publisher': publisher, 'link': link
                    })

            # 打包完整資料
            # 必須先定義 test_dates
            test_dates = df_tech.index[train_size:]
            
            dashboard_data = {
                'timestamp_id': timestamp,
                'ticker': stock_ticker,
                'last_real': last_real,
                'last_pred': last_pred,
                'diff': diff,
                'diff_pct': diff_pct,
                'params': {'n_estimators': n_estimators, 'look_back_days': look_back_days},
                'prediction_chart': {
                    'dates': test_dates.strftime('%Y-%m-%d').tolist(), # Convert to string list for JSON
                    'y_real': y_test_original.tolist(),
                    'y_pred': y_pred_original.tolist()
                },
                'feature_importance': {
                    'names': feature_columns,
                    'values': feature_importance_avg.tolist()
                },
                'historical_data': {
                    'dates': df.index.strftime('%Y-%m-%d').tolist(),
                    'close': df['Close'].tolist()
                },
                'commentary': commentary,
                'news': news_data
            }
            
            # --- 渲染儀表板 ---
            render_analysis_dashboard(dashboard_data)
            
            # --- 儲存機制 ---
            # 1. 儲存詳細 JSON
            save_analysis_snapshot(dashboard_data)
            
            # 2. 儲存 CSV 摘要 (與舊有格式相容)
            # 取得股票名稱 (用於顯示)
            display_ticker_name = stock_ticker
            try:
                # 嘗試取得詳細名稱並翻譯
                stock_info = yf.Ticker(stock_ticker).info
                stock_name_en = stock_info.get('longName', stock_info.get('shortName', ''))
                if stock_name_en:
                    stock_name_zh = translate_text(stock_name_en)
                    display_ticker_name = f"{stock_ticker} ({stock_name_zh})"
            except Exception as e:
                print(f"無法取得股票名稱: {e}")

            record = {
                '預測時間': timestamp,
                '股票': display_ticker_name, # 改為顯示名稱
                '實際價格': round(last_real, 2),
                '預測價格': round(last_pred, 2),
                '價差': round(diff, 2),
                '誤差(%)': f"{diff_pct:.2f}%",
                '決策樹數量': n_estimators,
                '參考天數': look_back_days,
                '資料起始日': str(start_date)
            }
            
            history_file = 'prediction_history.csv'
            df_record = pd.DataFrame([record])
            
            if not os.path.exists(history_file):
                df_record.to_csv(history_file, index=False)
            else:
                df_record.to_csv(history_file, mode='a', header=False, index=False)
                
            st.toast("✅ 分析結果與詳細圖表已儲存！")
            
            # --- 顯示歷史紀錄 ---
            manage_history()

    except Exception as e:
        st.error(f"發生錯誤: {e}")
        # 印出 traceback 以便除錯
        import traceback
        st.text(traceback.format_exc())
else:
    st.info("請在左側調整參數並點擊「開始預測」按鈕。")
    
    # --- 顯示歷史紀錄 (使用函式) ---
    manage_history()
