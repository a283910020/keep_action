# keep_action

Keep 动作骨骼序列匹配系统 — 输入 17 点骨骼图序列和动作图像/视频，识别对应的 Keep 动作。

## 项目结构

```
keep_action/
├── config.yaml              # 全局配置
├── requirements.txt         # 依赖清单
├── scripts/
│   ├── extract_skeletons.py # 从 Keep 视频批量提取骨骼
│   └── match.py             # 输入处理 + 多模态匹配
├── src/
│   ├── pose_extractor.py    # MMPose 姿态估计封装
│   ├── skeleton_utils.py    # 骨骼标准化、关节角度计算
│   ├── dtw_matcher.py       # DTW 骨骼序列匹配
│   ├── text_matcher.py      # 文本语义匹配 (TF-IDF / text2vec)
│   ├── multimodal_matcher.py # 骨骼+文本多模态融合
│   └── database.py          # 骨骼参考数据库管理
├── data/
│   └── skeleton_db/         # 提取后的骨骼数据库 (不入库)
└── outputs/                 # 匹配结果输出 (不入库)
```

## 环境要求

- Python 3.10+
- CUDA GPU (MMPose 推理)
- 依赖见 `requirements.txt`

## 使用流程

### 1. 构建骨骼参考数据库

```bash
python scripts/extract_skeletons.py
```

对 Keep 的 6000+ 视频提取 COCO 17-keypoint 骨骼序列，存入 `data/skeleton_db/`。

### 2. 匹配动作

```bash
python scripts/match.py --input <video_or_image_path>
```

输入骨骼序列 → 骨骼 DTW 匹配 → 文本语义精排 → 输出 top-K 匹配结果。

## 匹配算法

| 层级 | 方法 | 说明 |
|------|------|------|
| L1 | 姿态类型粗筛 | 站姿/跪姿/卧姿/坐姿分类 |
| L2 | FastDTW 关节角度匹配 | 容忍速度差异的动态序列匹配 |
| L3 | TF-IDF 文本语义精排 | 利用动作描述文本辅助 |

## 数据来源

Keep 动作库数据位于 `/home/cc/Desktop/keep_data/data/`（不入 Git 仓库）。