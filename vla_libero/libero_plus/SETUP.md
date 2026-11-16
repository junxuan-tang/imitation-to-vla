# LIBERO-Plus：不动现有环境的隔离安装

LIBERO-Plus 是 LIBERO 的分支（[sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)），加了 7 类扰动、约一万个任务。
LeRobot 自带 `libero_plus` 环境类型，但官方 Dockerfile 的装法会卸掉 `hf-libero`，标准 LIBERO 评测就跑不了了。
这里改成：代码、额外依赖、配置各放一个单独目录，只在评测命令前设环境变量时才生效。

```bash
D=/data   # 任意有 20 GB 空间的位置
git clone https://github.com/sylvestf/LIBERO-plus.git $D/libero-plus && git -C $D/libero-plus checkout 4976dc3
touch $D/libero-plus/libero/__init__.py          # 让它能作为 libero 包被导入
sudo apt-get install -y libmagickwand-dev          # 图像噪声扰动用的 ImageMagick
pip install --no-deps --target $D/libero_plus_overlay "gym==0.26.2" gym-notices "Wand==0.6.13"
hf download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir $D/libero-plus-dl   # 6.4 GB 场景素材
python -m zipfile -e $D/libero-plus-dl/assets.zip $D/libero-plus-dl/extract
mv "$(find $D/libero-plus-dl/extract -type d -name assets | awk '{print length, $0}' | sort -n | head -1 | cut -d' ' -f2-)" \
   $D/libero-plus/libero/libero/assets
R=$D/libero-plus/libero/libero; mkdir -p $D/libero_plus_cfg
printf "benchmark_root: $R\nassets: $R/assets\nbddl_files: $R/bddl_files\ndatasets: $R/../datasets\ninit_states: $R/init_files\n" \
  > $D/libero_plus_cfg/config.yaml

export LIBERO_PLUS_ROOT=$D/libero-plus LIBERO_PLUS_OVERLAY=$D/libero_plus_overlay LIBERO_PLUS_CFG=$D/libero_plus_cfg
# 检查：应打印 .../libero-plus/libero/__init__.py
PYTHONPATH=$LIBERO_PLUS_ROOT:$LIBERO_PLUS_OVERLAY LIBERO_CONFIG_PATH=$LIBERO_PLUS_CFG python -c "import libero; print(libero.__file__)"
```

## 遇到的两个问题（传感器噪声一类）

1. **NumPy 2.0 不兼容**：加噪代码用了已删除的 `np.float_`，报 `AttributeError`。在克隆目录里替换成 `np.float64` 即可：
   `grep -rl -E "np\.float_\b" $LIBERO_PLUS_ROOT/libero | xargs sed -i -E 's/np\.float_\b/np.float64/g'`
2. **画面尺寸不一致**：修完上一条后报 `operands could not be broadcast together with shapes (360,360,3) (256,256,1)`。
   LIBERO-Plus 的噪声图按 256×256 写死，而 LeRobot 的 LIBERO 环境默认渲染 360×360。尚未修复，所以评测暂时跳过这一类。
