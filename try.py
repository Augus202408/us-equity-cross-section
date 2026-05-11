"""
try.py
------
Quick sanity check for generated features.
Run from project root: python try.py
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from pathlib import Path

from src.utils.config_loader import load_feature_config

cfg          = load_feature_config()
features_dir = cfg.output.features_dir
id_col       = cfg.data.stock_id_col

files = sorted(features_dir.glob(f"{cfg.output.file_prefix}*.parquet"))
if not files:
    print("没有找到特征文件。")
    sys.exit(0)

# 随便读 3 个文件：第一个、中间、最后一个
sample = [files[0], files[len(files)//2], files[-1]]

for f in sample:
    print(f"\n{'='*60}")
    print(f"文件: {f.name}")
    df = pd.read_parquet(f)
    print(f"shape: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"dtypes:\n{df.dtypes}")
    print(f"\n前5行:\n{df.head()}")
    print(f"\n基本统计:\n{df.describe()}")