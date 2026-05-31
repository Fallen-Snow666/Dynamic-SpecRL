#!/bin/bash
# latex2sympy (eval) 会安装 antlr4 4.11.x，导致 Hydra/OmegaConf 无法 import VERL。
# 在训练、merge checkpoint 前调用本函数恢复 4.9.3。

fix_antlr_for_verl() {
  echo "[INFO] 确保 antlr4-python3-runtime==4.9.3（VERL / Hydra / OmegaConf）"
  pip install -q 'antlr4-python3-runtime==4.9.3'
}
