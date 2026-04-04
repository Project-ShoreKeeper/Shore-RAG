# Sử dụng Python 3.13 slim
FROM python:3.13-slim

# Thiết lập encoding UTF-8 bắt buộc cho Python để sửa lỗi surrogate khi gõ Tiếng Việt/copy paste
ENV PYTHONIOENCODING=utf-8
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# Thiết lập thư mục làm việc
WORKDIR /app

# Cài đặt các gói phụ thuộc hệ thống cần thiết cho unstructured/pypdf và OpenCV
RUN apt-get update && apt-get install -y \
    build-essential \
    libmagic-dev \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy và cài đặt thư viện Python trước (tận dụng Docker layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn vào container
COPY . .

# Chạy script RAG
CMD ["python", "main.py"]
