from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import webcolors

# 读取图片
def get_dominant_colors(image_path, num_colors=5):
    # 打开图片
    img = Image.open(image_path)
    # 转换为RGB模式
    img = img.convert('RGB')
    # 调整图片大小以提高处理速度
    img = img.resize((100, 100))
    # 将图片转换为numpy数组
    img_array = np.array(img)
    # 重塑数组为二维
    img_array = img_array.reshape((img_array.shape[0] * img_array.shape[1], 3))
    
    # 使用KMeans聚类提取主色调
    kmeans = KMeans(n_clusters=num_colors, random_state=42)
    kmeans.fit(img_array)
    
    # 获取聚类中心（主色调）
    dominant_colors = kmeans.cluster_centers_.astype(int)
    
    # 计算每个颜色的占比
    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    color_percentages = counts / counts.sum()
    
    # 按占比排序
    sorted_indices = np.argsort(color_percentages)[::-1]
    dominant_colors = dominant_colors[sorted_indices]
    color_percentages = color_percentages[sorted_indices]
    
    return dominant_colors, color_percentages

# 将RGB转换为十六进制
def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])

# 分析图片色彩
def analyze_image(image_path):
    print("正在分析图片色彩...")
    dominant_colors, color_percentages = get_dominant_colors(image_path, 5)
    
    print("\n主色调分析结果：")
    for i, (color, percentage) in enumerate(zip(dominant_colors, color_percentages)):
        hex_color = rgb_to_hex(color)
        print(f"颜色 {i+1}: RGB{tuple(color)} | {hex_color} | 占比: {percentage:.2%}")
    
    # 打印图片基本信息
    img = Image.open(image_path)
    print(f"\n图片基本信息：")
    print(f"尺寸: {img.size}")
    print(f"模式: {img.mode}")
    print(f"格式: {img.format}")

if __name__ == "__main__":
    image_path = "image.jpg"
    analyze_image(image_path)
