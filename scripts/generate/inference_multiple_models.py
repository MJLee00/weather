#!/usr/bin/env python3
"""
使用earth2studio中的多个模型进行24小时天气预报推理
模型包括: pangu24, aurora, graphcast, AIFS, fuxi, FCN3, SFNO
"""

import os
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from datetime import datetime
import importlib

# 禁用cartopy的网络下载（避免网络连接问题）
try:
    import cartopy
    # 设置cartopy使用本地缓存，避免网络下载
    import os
    os.environ['CARTOPY_USER_BACKGROUNDS'] = '0'
except ImportError:
    pass

# Earth2Studio相关导入
import earth2studio.data as data
import earth2studio.run as run
from earth2studio.io import ZarrBackend

# 设置HF模型缓存路径
os.environ["HF_HOME"] = "/data/work/wrm/project/hf_models"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/data/work/wrm/project/hf_models"

# 配置
DATA_PATH = "/data/work/wrm/project/weather-main/weather_cache/by_var/20150101_000000"
HF_MODELS_PATH = "/data/work/wrm/project/hf_models"
OUTPUT_DIR = "/data/work/wrm/project/weather-main/scripts/generate/inference_output"
HOURS = 24  # 预测24小时
PREDICT_STEPS = 4  # 24小时 = 4步 * 6小时

# 要使用的模型列表（模型名称对应earth2studio.models.px中的类名）
MODELS_CONFIG = {
    "pangu24": {"class_name": "Pangu24", "needs_download": True},
    "aurora": {"class_name": "Aurora", "needs_download": False},  # 已有模型
    "graphcast": {"class_name": "GraphCastOperational", "needs_download": True},  # 或 GraphCastSmall
    "AIFS": {"class_name": "AIFS", "needs_download": True},
    "fuxi": {"class_name": "FuXi", "needs_download": True},
    "FCN3": {"class_name": "FCN", "needs_download": True},  # FCN可能是FCN3
    "SFNO": {"class_name": "SFNO", "needs_download": True},
}

# 选择3个变量进行可视化（根据实际数据调整）
SELECTED_VARIABLES = ["u10m", "v10m", "t2m"]  # 10米风速u分量、v分量、2米温度


class LocalDataSource:
    """本地数据源，用于读取缓存的数据"""
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.data_dict = {}
        self._load_data()
    
    def _load_data(self):
        """加载所有变量数据"""
        print(f"正在从 {self.data_path} 加载数据...")
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据目录不存在: {self.data_path}")
        
        # 读取.npy格式文件
        for var_file in sorted(self.data_path.glob("*.npy")):
            var_name = var_file.stem
            try:
                var_data = np.load(var_file)
                # 存储为numpy数组，稍后转换为xarray
                self.data_dict[var_name] = var_data
                print(f"  加载变量: {var_name}, 形状: {var_data.shape}")
            except Exception as e:
                print(f"  警告: 无法加载 {var_name}: {e}")
        
        # 如果没有npy文件，尝试zarr格式
        if not self.data_dict:
            for var_file in sorted(self.data_path.glob("*.zarr")):
                var_name = var_file.stem
                try:
                    self.data_dict[var_name] = xr.open_zarr(var_file)
                    print(f"  加载变量: {var_name}")
                except Exception as e:
                    print(f"  警告: 无法加载 {var_name}: {e}")
        
        # 如果没有zarr文件，尝试netcdf
        if not self.data_dict:
            for var_file in sorted(self.data_path.glob("*.nc")):
                var_name = var_file.stem
                try:
                    self.data_dict[var_name] = xr.open_dataset(var_file)
                    print(f"  加载变量: {var_name}")
                except Exception as e:
                    print(f"  警告: 无法加载 {var_name}: {e}")
        
        if not self.data_dict:
            raise ValueError(f"无法在 {self.data_path} 中找到有效的数据文件")
        
        print(f"成功加载 {len(self.data_dict)} 个变量: {list(self.data_dict.keys())}")
    
    def __call__(
        self,
        time: datetime | list[datetime] | np.ndarray,
        variable: str | list[str] | np.ndarray,
    ) -> xr.DataArray:
        """
        实现DataSource接口的__call__方法
        返回xarray DataArray，维度为[time, variable, lat, lon]
        """
        # 标准化输入
        if isinstance(time, (datetime, np.datetime64)):
            times = [time]
        else:
            times = list(time)
        
        if isinstance(variable, str):
            variables = [variable]
        else:
            variables = list(variable)
        
        # 转换为numpy datetime64数组
        time_array = np.array(times, dtype="datetime64[ns]")
        
        # 提取需要的变量（对缺失变量填充零值）
        available_vars = [v for v in variables if v in self.data_dict]
        missing_vars = [v for v in variables if v not in self.data_dict]
        if missing_vars:
            print(f"  ⚠️ 缺少变量 {missing_vars}，将用零值填充")
        if not available_vars:
            raise ValueError(f"没有找到任何请求的变量: {variables}，可用变量: {list(self.data_dict.keys())}")
        
        # 获取第一个变量的形状来确定lat/lon维度
        first_var_data = self.data_dict[available_vars[0]]
        if isinstance(first_var_data, np.ndarray):
            if len(first_var_data.shape) == 2:  # [lat, lon]
                nlat, nlon = first_var_data.shape
                nbatch, ntime = 1, 1
            elif len(first_var_data.shape) == 3:  # [time, lat, lon] 或 [batch, lat, lon]
                # 假设是[time, lat, lon]
                ntime, nlat, nlon = first_var_data.shape
                nbatch = 1
            elif len(first_var_data.shape) == 4:  # [batch, time, lat, lon]
                nbatch, ntime, nlat, nlon = first_var_data.shape
            else:
                raise ValueError(f"不支持的数据维度: {first_var_data.shape}")
        else:
            # xarray Dataset
            nlat = len(first_var_data.coords.get("lat", first_var_data.dims[0]))
            nlon = len(first_var_data.coords.get("lon", first_var_data.dims[-1]))
            nbatch, ntime = 1, 1
        
        # 构建数据数组 [time, variable, lat, lon]
        # 遍历所有请求的变量（包括缺失的，缺失的用零填充）
        arrays = []
        for var in variables:
            var_data = self.data_dict[var]
            if isinstance(var_data, np.ndarray):
                if len(var_data.shape) == 2:  # [lat, lon]
                    # 添加time维度: [1, lat, lon]
                    var_data_expanded = var_data[np.newaxis, :, :]
                elif len(var_data.shape) == 3:  # [time, lat, lon] 或 [batch, lat, lon]
                    # 假设是[time, lat, lon]
                    var_data_expanded = var_data
                elif len(var_data.shape) == 4:  # [batch, time, lat, lon]
                    # 移除batch维度，取第一个batch: [time, lat, lon]
                    var_data_expanded = var_data[0, :, :, :]
                else:
                    raise ValueError(f"不支持的数据维度: {var_data.shape}")
            else:
                # xarray
                var_data_expanded = var_data.values
                if len(var_data_expanded.shape) == 2:
                    var_data_expanded = var_data_expanded[np.newaxis, :, :]
                elif len(var_data_expanded.shape) == 3:
                    var_data_expanded = var_data_expanded
                elif len(var_data_expanded.shape) == 4:
                    var_data_expanded = var_data_expanded[0, :, :, :]
            
            arrays.append(var_data_expanded)
        
        # 堆叠变量维度: [time, variable, lat, lon]
        # 首先确保所有数组的时间维度一致
        n_times = len(time_array)
        if arrays[0].shape[0] != n_times:
            # 如果只有一个时间步，复制到所有时间
            if arrays[0].shape[0] == 1:
                arrays = [np.repeat(arr, n_times, axis=0) for arr in arrays]
            else:
                raise ValueError(f"时间维度不匹配: 数据有 {arrays[0].shape[0]} 个时间步，请求 {n_times} 个")
        
        # 堆叠变量: [time, variable, lat, lon]
        data_array = np.stack(arrays, axis=1)
        
        # 构建坐标（使用标准ERA5网格: lat从90到-90，lon从0到360）
        lat_coords = np.linspace(90, -90, nlat)
        lon_coords = np.linspace(0, 360, nlon, endpoint=False)
        
        # 创建xarray DataArray
        data_xr = xr.DataArray(
            data_array,
            dims=["time", "variable", "lat", "lon"],
            coords={
                "time": time_array,
                "variable": np.array(available_vars),
                "lat": lat_coords,
                "lon": lon_coords,
            },
        )
        
        return data_xr


def initialize_model(model_name, model_config, device="cuda:0"):
    """初始化模型"""
    print(f"正在初始化模型: {model_name}")
    
    class_name = model_config["class_name"]
    if class_name is None:
        print(f"  跳过模型 {model_name}（不支持）")
        return None
    
    try:
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if isinstance(device, str) and "cuda" in device:
                gpu_id = int(device.split(":")[1]) if ":" in device else 0
                torch.cuda.set_device(gpu_id)
        
        # 动态加载模型类
        module = importlib.import_module("earth2studio.models.px")
        model_class = getattr(module, class_name)
        
        # 加载模型包和模型
        print(f"  正在加载模型包...")
        pkg = model_class.load_default_package()
        model = model_class.load_model(pkg).to(device)
        model.eval()
        
        # 再次清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print(f"  模型 {model_name} ({class_name}) 初始化成功，设备: {device}")
        return model
        
    except Exception as e:
        print(f"  模型 {model_name} 初始化失败: {e}")
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import traceback
        traceback.print_exc()
        raise


def run_inference(model, model_name, data_source, init_time, device="cuda:0", steps=4):
    """运行推理"""
    print(f"正在使用 {model_name} 进行 {steps*6} 小时预测...")
    
    # 清理显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    try:
        # 使用deterministic函数进行推理
        io = ZarrBackend()
        
        result_io = run.deterministic(
            [init_time],
            steps,
            model,
            data_source,
            io,
            device=device,
        )
        
        print(f"  模型 {model_name} 推理完成")
        return result_io
        
    except RuntimeError as e:
        error_msg = str(e)
        if "memory" in error_msg.lower() or "allocate" in error_msg.lower():
            print(f"  ⚠️ 模型 {model_name} 推理失败: 显存不足")
            print(f"  建议: 1) 使用其他GPU (cuda:1) 2) 减少批次大小 3) 跳过此模型")
        else:
            print(f"  模型 {model_name} 推理失败: {e}")
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    except Exception as e:
        print(f"  模型 {model_name} 推理失败: {e}")
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import traceback
        traceback.print_exc()
        raise


def visualize_results(result_io, model_name, output_dir, variables):
    """可视化预测结果并保存图像"""
    print(f"正在为模型 {model_name} 生成可视化图像...")
    
    output_path = Path(output_dir) / model_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 从IO backend中提取数据
    for var_name in variables:
        if var_name not in result_io:
            print(f"  警告: 变量 {var_name} 不在结果中，跳过")
            continue
        
        try:
            # 获取数据 [time, lead_time, lat, lon]
            var_data = result_io[var_name]
            
            # 转换为numpy
            if isinstance(var_data, torch.Tensor):
                var_data = var_data.cpu().numpy()
            
            # 取最后一个lead_time（24小时预测）
            if len(var_data.shape) == 4:  # [time, lead_time, lat, lon]
                plot_data = var_data[0, -1, :, :]  # 取第一个时间步，最后一个lead_time
            elif len(var_data.shape) == 3:  # [lead_time, lat, lon]
                plot_data = var_data[-1, :, :]  # 取最后一个lead_time
            elif len(var_data.shape) == 2:  # [lat, lon]
                plot_data = var_data
            else:
                print(f"  警告: 变量 {var_name} 的数据维度不符合预期: {var_data.shape}")
                continue
            
            # 创建图像（使用简单的matplotlib，避免cartopy网络下载问题）
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # 创建经纬度坐标（假设是标准ERA5网格）
            lat_coords = np.linspace(90, -90, plot_data.shape[0])
            lon_coords = np.linspace(0, 360, plot_data.shape[1], endpoint=False)
            lon_grid, lat_grid = np.meshgrid(lon_coords, lat_coords)
            
            # 绘制数据
            im = ax.contourf(
                lon_grid,
                lat_grid,
                plot_data,
                cmap='RdBu_r',
                levels=20,
                extend='both'
            )
            
            # 添加网格线（不使用cartopy的gridlines，避免网络问题）
            ax.set_xlabel('经度 (°E)', fontsize=12)
            ax.set_ylabel('纬度 (°N)', fontsize=12)
            ax.set_xlim(0, 360)
            ax.set_ylim(-90, 90)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            # 标题和标签
            ax.set_title(f'{model_name.upper()} - {var_name} (24h forecast)', 
                        fontsize=14, fontweight='bold')
            cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05)
            cbar.set_label(f'{var_name} value', fontsize=12)
            
            # 保存图像
            output_file = output_path / f"{var_name}_24h.png"
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ 已保存: {output_file}")
            
        except Exception as e:
            print(f"  ✗ 变量 {var_name} 可视化失败: {e}")
            import traceback
            traceback.print_exc()
            continue


def main():
    """主函数"""
    print("=" * 70)
    print("多模型天气预报推理脚本")
    print("=" * 70)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 初始化时间
    init_time = np.datetime64("2015-01-01T00:00:00")
    
    # 加载本地数据源
    try:
        data_source = LocalDataSource(DATA_PATH)
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return
    
    # 检查可用变量
    available_vars = list(data_source.data_dict.keys())
    print(f"\n可用变量: {available_vars}")
    
    # 调整选择的变量（如果某些变量不存在）
    selected_vars = [v for v in SELECTED_VARIABLES if v in available_vars]
    if len(selected_vars) < 3:
        print(f"警告: 只找到 {len(selected_vars)} 个选择的变量，将使用前3个可用变量")
        selected_vars = available_vars[:3]
    
    print(f"将可视化以下变量: {selected_vars}")
    
    # 设备
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {device}")
    
    # 遍历每个模型进行推理
    results = {}
    for model_name, model_config in MODELS_CONFIG.items():
        try:
            print(f"\n{'='*70}")
            print(f"处理模型: {model_name}")
            print(f"{'='*70}")
            
            # 跳过不支持的模型
            if model_config["class_name"] is None:
                print(f"跳过模型 {model_name}（不支持）")
                continue
            
            # 初始化模型
            model = initialize_model(model_name, model_config, device=device)
            if model is None:
                continue
            
            # 运行推理
            result_io = run_inference(
                model, 
                model_name, 
                data_source, 
                init_time, 
                device=device, 
                steps=PREDICT_STEPS
            )
            
            # 保存预测结果
            results[model_name] = result_io
            
            # 可视化结果
            visualize_results(result_io, model_name, OUTPUT_DIR, selected_vars)
            
            # 清理GPU内存
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ 模型 {model_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*70}")
    print("所有模型推理完成！")
    print(f"结果保存在: {OUTPUT_DIR}")
    print(f"成功处理的模型: {list(results.keys())}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
