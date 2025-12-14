# 使用輕量級的 Python Image
FROM python:3.9-slim

# 設定工作目錄
WORKDIR /app

# 複製必要的檔案
COPY requirements.txt .
COPY app.py .
# 如果有其他資源資料夾也需要複製 (例如 .streamlit config, 圖片等，但目前沒有)

# 安裝相依套件
RUN pip install --no-cache-dir -r requirements.txt

# 設定 Streamlit 預設 Port 為 8080 (Cloud Run 標準)
ENV PORT=8080

# 啟動指令
CMD streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
