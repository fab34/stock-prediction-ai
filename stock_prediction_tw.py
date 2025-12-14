import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import datetime
import matplotlib

# --- Configuration ---
STOCK_TICKER = '2330.TW'  # 台積電
START_DATE = '2015-01-01'
END_DATE = datetime.datetime.now().strftime('%Y-%m-%d')
LOOK_BACK = 60  # 預測下一天所需的過去天數

# 設定中文字型 (專為 Mac 優化)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False # 解決負號顯示問題

def fetch_data(ticker, start, end):
    print(f"正在抓取 {ticker} 的資料，從 {start} 到 {end}...")
    df = yf.download(ticker, start=start, end=end)
    if df.empty:
        raise ValueError("抓不到資料，請檢查股票代號或網路連線。")
    # 確保欄位是平展的 (有時 yfinance 會回傳 MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def calculate_technical_indicators(df):
    print("正在計算技術指標...")
    df = df.copy()
    
    # 移動平均線
    df['MA7'] = df['Close'].rolling(window=7).mean()
    df['MA21'] = df['Close'].rolling(window=21).mean()
    
    # MACD
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # 布林通道 (Bollinger Bands)
    df['20SD'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['MA21'] + (df['20SD'] * 2)
    df['Lower_Band'] = df['MA21'] - (df['20SD'] * 2)
    
    # 動量 (Momentum) - 價格變化
    df['Momentum'] = df['Close'] - df['Close'].shift(1)
    
    df.dropna(inplace=True)
    return df

def create_dataset(dataset, look_back=60):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i])
        y.append(dataset[i, 0]) # 預測 'Close' 收盤價 (index 0)
    return np.array(X), np.array(y)

def main():
    # 1. 抓取資料
    df = fetch_data(STOCK_TICKER, START_DATE, END_DATE)
    
    # 2. 計算技術指標
    df = calculate_technical_indicators(df)
    
    # 選擇特徵。
    feature_columns = ['Close', 'MA7', 'MA21', 'MACD', 'Upper_Band', 'Lower_Band', 'Momentum']
    data = df[feature_columns].values
    
    # 3. 資料前處理 (正規化)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # 切分 訓練集/測試集 (80/20)
    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - LOOK_BACK:] 
    
    X_train, y_train = create_dataset(train_data, LOOK_BACK)
    X_test, y_test = create_dataset(test_data, LOOK_BACK)
    
    # 4. 建立 LSTM 模型
    print("正在建立 LSTM 模型...")
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1)) # 預測下一個 'Close' 值
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    # 5. 訓練模型
    print("正在訓練模型 (這可能需要幾分鐘)...")
    history = model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)
    
    # 6. 進行預測
    print("正在進行預測...")
    predictions = model.predict(X_test)
    
    # 反正規化 (Inverse Transform) 以取得真實價格
    # 我們只預測了第 0 欄 ('Close')，但 scaler 需要完整的形狀。
    # 我們需要建立一個相同形狀的矩陣來進行反正規化。
    
    # 建立一個佔位矩陣
    prediction_copies = np.repeat(predictions, scaled_data.shape[1], axis=-1)
    y_pred_original = scaler.inverse_transform(prediction_copies)[:, 0] # 取出第 0 欄
    
    # 對真實值 y_test 做一樣的事
    y_test_reshaped = y_test.reshape(-1, 1)
    y_test_copies = np.repeat(y_test_reshaped, scaled_data.shape[1], axis=-1)
    y_test_original = scaler.inverse_transform(y_test_copies)[:, 0]
    
    # 7. 視覺化結果
    print("正在儲存圖表...")
    plt.figure(figsize=(14, 7))
    plt.plot(df.index[train_size:], y_test_original, color='blue', label='實際股價')
    plt.plot(df.index[train_size:], y_pred_original, color='red', label='預測股價')
    plt.title(f'{STOCK_TICKER} 股價預測 (LSTM)')
    plt.xlabel('日期')
    plt.ylabel('價格 (TWD)')
    plt.legend()
    plt.grid(True)
    plt.savefig('prediction_result.png')
    print("完成！結果已儲存為 'prediction_result.png'。")

if __name__ == "__main__":
    main()
