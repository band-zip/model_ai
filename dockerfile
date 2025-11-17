# 使用官方 Python 基础镜像
FROM docker.1ms.run/library/python:3.11-slim

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .

# 安装依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 复制代码（可选，如果已有脚本）
COPY . .

# 不暴露端口，也不自动启动程序
# 容器启动后进入交互模式（适合开发）
CMD ["bash"]
