# src/environment.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import earth2studio.data as data
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import importlib
import earth2studio.run as run
from earth2studio.io import ZarrBackend
from concurrent.futures import ThreadPoolExecutor, as_completed

# 假设 src.config 是一个配置文件，其中定义了所有大写常量
import os

try:
    from src.config import (
        DEVICE, VARIABLES, BASE_MODELS, NUM_BASE_MODELS, BIAS,
        FORECAST_LEAD_TIME_HOURS, PREDICT_TIME, MAX_STEPS_PER_EPISODE,
        PREDICTION_CACHE_DIR, USE_PREDICTION_CACHE,
        WEATHER_CACHE_DIR, USE_WEATHER_CACHE,
        FULL_PREDICTION_CACHE_DIR, SAVE_FULL_PREDICTION
    )
except ImportError:
    # 临时占位符，以便代码可以在没有外部 config 文件时运行，但生产环境必须定义这些常量
    print("WARNING: Using placeholder configuration. Please ensure src/config.py exists.")
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    VARIABLES = ['t2m', 'z500'] 
    BASE_MODELS = ['FCN', 'Pangu'] # 示例模型
    NUM_BASE_MODELS = len(BASE_MODELS)
    FORECAST_LEAD_TIME_HOURS = 6
    PREDICT_TIME = 8 # 48小时
    MAX_STEPS_PER_EPISODE = 100
    PREDICTION_CACHE_DIR = "./predictions_cache"
    USE_PREDICTION_CACHE = True
    WEATHER_CACHE_DIR = "./weather_cache"
    USE_WEATHER_CACHE = True
    FULL_PREDICTION_CACHE_DIR = "./predictions_cache_full"
    SAVE_FULL_PREDICTION = True 
    
# =========================================================================
# 辅助函数: 预测缓存管理
# =========================================================================

def _get_cache_path(model_name: str, start_time: datetime, cache_dir: str = None) -> str:
    """
    生成预测缓存文件的路径。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        cache_dir: 缓存目录
    
    返回:
        缓存文件的完整路径
    """
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    
    # 将时间格式化为文件名安全的字符串
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    
    # 创建模型专属子目录
    model_cache_dir = os.path.join(cache_dir, model_name)
    
    return os.path.join(model_cache_dir, f"{time_str}.npy")


def load_cached_prediction(model_name: str, start_time: datetime, cache_dir: str = None):
    """
    尝试加载缓存的预测结果。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        cache_dir: 缓存目录
    
    返回:
        numpy数组 (如果缓存存在) 或 None (如果不存在)
    """
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            prediction = np.load(cache_path)
            print(f"✅ Loaded cached prediction for {model_name} at {start_time}")
            return prediction
        except Exception as e:
            print(f"⚠️ Failed to load cache for {model_name}: {e}")
            return None
    
    return None


def save_prediction_cache(model_name: str, start_time: datetime, prediction: np.ndarray, cache_dir: str = None):
    """
    保存预测结果到缓存。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        prediction: 要保存的预测结果 (numpy数组)
        cache_dir: 缓存目录
    """
    if cache_dir is None:
        cache_dir = PREDICTION_CACHE_DIR
    
    cache_path = _get_cache_path(model_name, start_time, cache_dir)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    try:
        np.save(cache_path, prediction)
        print(f"💾 Saved prediction cache for {model_name} at {start_time}")
    except Exception as e:
        print(f"⚠️ Failed to save cache for {model_name}: {e}")


def save_full_prediction_cache(model_name: str, start_time: datetime, io_backend, cache_dir: str = None):
    """
    保存完整预测结果（所有变量）到缓存。
    
    目录结构: {cache_dir}/{model_name}/{time_str}/{variable_name}.npy
    例如: ./weather_cache/Pangu6/20220101_000000/t850.npy
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        io_backend: ZarrBackend 推理输出对象
        cache_dir: 缓存目录
    """
    if cache_dir is None:
        cache_dir = FULL_PREDICTION_CACHE_DIR
    
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(cache_dir, model_name, time_str)
    
    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 获取所有可用的变量名
        all_variables = list(io_backend.root.keys())
        
        saved_count = 0
        for var_name in all_variables:
            try:
                # 获取变量数据 [B, T, H, W]
                var_data = io_backend[var_name][:]  # 完整数据包含初始时刻
                var_path = os.path.join(output_dir, f"{var_name}.npy")
                np.save(var_path, var_data)
                saved_count += 1
            except Exception as e:
                print(f"⚠️ Failed to save variable {var_name}: {e}")
        
        # 保存元信息
        meta_path = os.path.join(output_dir, "_meta.txt")
        with open(meta_path, 'w') as f:
            f.write(f"model: {model_name}\n")
            f.write(f"time: {start_time}\n")
            f.write(f"variables: {len(all_variables)}\n")
            f.write(f"variable_list: {','.join(all_variables)}\n")
        
        print(f"💾 Saved full prediction ({saved_count} vars) to {output_dir}")
    except Exception as e:
        print(f"⚠️ Failed to save full prediction cache for {model_name}: {e}")


def load_full_prediction_cache(model_name: str, start_time: datetime, variables: list = None, cache_dir: str = None):
    """
    加载完整预测缓存中的指定变量。
    
    参数:
        model_name: 模型名称
        start_time: 预测起始时间
        variables: 要加载的变量列表，None 表示加载所有
        cache_dir: 缓存目录
    
    返回:
        dict: {变量名: numpy数组} 或 None（如果缓存不存在）
    """
    if cache_dir is None:
        cache_dir = FULL_PREDICTION_CACHE_DIR
    
    time_str = start_time.strftime("%Y%m%d_%H%M%S")
    cache_dir_path = os.path.join(cache_dir, model_name, time_str)
    
    if not os.path.exists(cache_dir_path):
        return None
    
    try:
        result = {}
        
        # 如果没有指定变量，加载所有 npy 文件
        if variables is None:
            npy_files = [f for f in os.listdir(cache_dir_path) if f.endswith('.npy')]
            variables = [f[:-4] for f in npy_files]  # 去掉 .npy 后缀
        
        for var_name in variables:
            var_path = os.path.join(cache_dir_path, f"{var_name}.npy")
            if os.path.exists(var_path):
                result[var_name] = np.load(var_path)
        
        if result:
            print(f"✅ Loaded {len(result)} vars from cache: {cache_dir_path}")
            return result
        return None
        
    except Exception as e:
        print(f"⚠️ Failed to load full prediction cache: {e}")
        return None


# =========================================================================
# 辅助函数: 按变量缓存天气数据（供模型输入使用）
# =========================================================================

def _get_var_cache_path(time: datetime, variable: str, cache_dir: str = None) -> str:
    """
    生成单个变量天气数据缓存文件的路径。
    
    目录结构: {cache_dir}/by_var/{time_str}/{variable}.npy
    """
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    
    time_str = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(cache_dir, "by_var", time_str, f"{variable}.npy")


def load_cached_var(time: datetime, variable: str, cache_dir: str = None):
    """
    加载单个变量的缓存数据。
    
    返回:
        numpy array 如果缓存存在，否则 None
    """
    cache_path = _get_var_cache_path(time, variable, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            return np.load(cache_path)
        except Exception as e:
            print(f"⚠️ Failed to load var cache {variable}: {e}")
            return None
    
    return None


def save_cached_var(time: datetime, variable: str, data_array: np.ndarray, cache_dir: str = None):
    """
    保存单个变量的数据到缓存。
    """
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    
    cache_path = _get_var_cache_path(time, variable, cache_dir)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    try:
        np.save(cache_path, data_array)
    except Exception as e:
        print(f"⚠️ Failed to save var cache {variable}: {e}")


def check_vars_cached(time: datetime, variables: list, cache_dir: str = None) -> bool:
    """
    检查所有变量是否都已缓存。
    """
    for var in variables:
        cache_path = _get_var_cache_path(time, var, cache_dir)
        if not os.path.exists(cache_path):
            return False
    return True


def cache_all_model_vars(data_source, time: datetime, variables: list, device, cache_dir: str = None):
    """
    缓存模型需要的所有变量。
    
    参数:
        data_source: WB2ERA5 数据源
        time: 时间点
        variables: 变量列表
        device: 计算设备
        cache_dir: 缓存目录
    """
    # 检查哪些变量需要缓存
    vars_to_cache = []
    for var in variables:
        if load_cached_var(time, var, cache_dir) is None:
            vars_to_cache.append(var)
    
    if not vars_to_cache:
        return  # 全部已缓存
    
    print(f"   ⬇️ Caching {len(vars_to_cache)} vars for {time}...")
    
    # 从 WB2 获取数据
    weather, coords = data.fetch_data(
        data_source,
        np.array([time], dtype="datetime64[ns]"),
        vars_to_cache,
        device=device,
    )
    
    # 分别保存每个变量
    weather_np = weather.cpu().numpy()
    for i, var in enumerate(vars_to_cache):
        var_data = weather_np[:, i, :, :]  # [B, H, W]
        save_cached_var(time, var, var_data, cache_dir)
    
    print(f"   💾 Cached {len(vars_to_cache)} vars for {time}")


def load_cached_model_vars(time: datetime, variables: list, cache_dir: str = None):
    """
    从缓存加载模型需要的所有变量。
    
    返回:
        (numpy array [B, V, H, W], success) 
    """
    var_arrays = []
    for var in variables:
        var_data = load_cached_var(time, var, cache_dir)
        if var_data is None:
            return None, False
        var_arrays.append(var_data)
    
    # 合并: [B, V, H, W]
    result = np.stack(var_arrays, axis=1)
    return result, True


# =========================================================================
# 辅助函数: 天气数据（Ground Truth）缓存管理
# =========================================================================

def _get_weather_cache_path(time: datetime, variables: list, cache_dir: str = None) -> str:
    """
    生成天气数据缓存文件的路径。
    
    参数:
        time: 时间点
        variables: 变量列表
        cache_dir: 缓存目录
    
    返回:
        缓存文件的完整路径
    """
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    
    # 将时间格式化为文件名安全的字符串
    time_str = time.strftime("%Y%m%d_%H%M%S")
    
    # 变量名组合作为子目录标识
    var_str = "_".join(sorted(variables))
    var_cache_dir = os.path.join(cache_dir, var_str)
    
    return os.path.join(var_cache_dir, f"{time_str}.npz")


def load_cached_weather(time: datetime, variables: list, cache_dir: str = None):
    """
    尝试加载缓存的天气数据。
    
    参数:
        time: 时间点
        variables: 变量列表
        cache_dir: 缓存目录
    
    返回:
        (weather_data, coords) 如果缓存存在，否则 (None, None)
    """
    cache_path = _get_weather_cache_path(time, variables, cache_dir)
    
    if os.path.exists(cache_path):
        try:
            cached = np.load(cache_path, allow_pickle=True)
            weather_data = cached['weather_data']
            coords = cached['coords'].item()  # .item() 将 0-d array 转回 dict
            print(f"✅ Loaded cached weather data for {time}")
            return weather_data, coords
        except Exception as e:
            print(f"⚠️ Failed to load weather cache: {e}")
            return None, None
    
    return None, None


def save_weather_cache(time: datetime, variables: list, weather_data, coords: dict, cache_dir: str = None):
    """
    保存天气数据到缓存。
    
    参数:
        time: 时间点
        variables: 变量列表
        weather_data: 天气数据 (numpy数组或tensor)
        coords: 坐标字典
        cache_dir: 缓存目录
    """
    if cache_dir is None:
        cache_dir = WEATHER_CACHE_DIR
    
    cache_path = _get_weather_cache_path(time, variables, cache_dir)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    
    try:
        # 将 tensor 转换为 numpy
        if hasattr(weather_data, 'cpu'):
            weather_data = weather_data.cpu().numpy()
        
        # 保存数据和坐标
        np.savez(cache_path, weather_data=weather_data, coords=coords)
        print(f"💾 Saved weather cache for {time}")
    except Exception as e:
        print(f"⚠️ Failed to save weather cache: {e}")


# =========================================================================
# 辅助函数: 安全加载模型到指定设备
# =========================================================================

def safe_load_model(model_class, target_gpu_index):
    """
    尝试将模型加载到指定的 GPU 索引上。

    参数:
        model_class: 要加载的模型类。
        target_gpu_index (int): 目标 GPU 的编号 (例如 0, 1, 2, ...)。

    返回:
        model_instance: 成功加载的模型实例。
    
    抛出:
        RuntimeError: 如果加载失败。
    """
    num_gpus = torch.cuda.device_count()
    
    if torch.cuda.is_available() and target_gpu_index < num_gpus:
        # 目标是 GPU
        device = torch.device(f'cuda:{target_gpu_index}')
    else:
        # 目标 GPU 不可用或 CUDA 不可用，回退到 CPU
        device = torch.device('cpu')
        
        if torch.cuda.is_available() and target_gpu_index >= num_gpus:
            print(f"⚠️ Target GPU index {target_gpu_index} out of range (max {num_gpus-1}). Loading model to CPU.")
        elif not torch.cuda.is_available():
            print("⚠️ CUDA not available. Loading model to CPU.")
    
    print(f"Attempting to load model to {device}...")
    try:
        # 使用 earth2studio 的默认包加载模型，并将其移动到目标设备
        model_package = model_class.load_default_package()
        model_instance = model_class.load_model(model_package).to(device)
        print(f"✅ Successfully loaded model to {device}")
        return model_instance
    except Exception as e:
        error_msg = f"❌ Failed to load model on {device}: {str(e)}"
        print(error_msg)
        raise RuntimeError(error_msg) from e

# =========================================================================
# 强化学习环境
# =========================================================================

class WeatherEnv(gym.Env):
    """一个为RL智能体设计的自定义天气预报环境"""
    
    # 元数据，与 gymnasium.Env 兼容
    metadata = {"render_modes": ["human"], "render_fps": 30}
    
    def __init__(self, start_date=datetime(2022, 1, 1), end_date=datetime(2022, 6, 1)):
        super(WeatherEnv, self).__init__()
        
        # 加载数据源和基础模型
        self.data_source = data.WB2ERA5(cache=True)
        self.base_models = {}
        self.model_devices = {}  # 记录每个模型所在的 GPU
        
        # 获取可用 GPU 数量
        num_gpus = torch.cuda.device_count()
        print(f"🖥️ Available GPUs: {num_gpus}")
        
        # 迭代加载模型，分配到多张卡上
        for idx, model_name in enumerate(BASE_MODELS):
            try:
                module = importlib.import_module("earth2studio.models.px")
                model_class = getattr(module, model_name, None)
                if model_class is None:
                    print(f"Model {model_name} not found in earth2studio.models.px")
                    continue
                
                # --- 设备分配逻辑：轮流分配到不同 GPU ---
                gpu_idx = idx % num_gpus if num_gpus > 0 else 0
                model_instance = safe_load_model(model_class, gpu_idx)
                
                self.base_models[model_name] = model_instance
                self.model_devices[model_name] = gpu_idx
                print(f"   {model_name} -> cuda:{gpu_idx}")
                
            except Exception as e:
                print(f"Error loading model {model_name}: {str(e)}. Skipping.")
        
        print(f"Loaded base models: {list(self.base_models.keys())}")
        
        self.lead_time = timedelta(hours=FORECAST_LEAD_TIME_HOURS)
        self.start_date = start_date
        self.end_date = end_date
        self.current_time = self.start_date
        self.step_count = 0 
        
        self.error_buffer = []
        # 确定 observation space 的形状
        self.action_space = spaces.Box(low=0, high=1, shape=(NUM_BASE_MODELS,), dtype=np.float32)
        data_x, data_coords = self.get_cur_weather(start_date)
        
        lat, lon = int(data_coords['lat'][0]), int(data_coords['lon'][0])
        
        self.observation_space = spaces.Dict({
            "weather_data": spaces.Box(low=-np.inf, high=np.inf, shape=(len(VARIABLES), lat, lon), dtype=np.float32),
            "model_mses": spaces.Box(low=0, high=np.inf, shape=(NUM_BASE_MODELS,), dtype=np.float32)
        })

    def get_cur_weather(self, time):
        import time as _time
        MAX_RETRY = 100

        # 尝试从缓存加载
        if USE_WEATHER_CACHE:
            cached_weather, cached_coords = load_cached_weather(time, VARIABLES)
            if cached_weather is not None:
                # 将 numpy 数组转换为 tensor 并移动到指定设备
                weather_tensor = torch.from_numpy(cached_weather).to(DEVICE)
                return weather_tensor, cached_coords

        # 缓存未命中，从远程获取
        for k in range(MAX_RETRY):
            try:
                weather, coords = data.fetch_data(
                    self.data_source,
                    np.array([time], dtype="datetime64[ns]"),
                    VARIABLES,
                    device=DEVICE,
                )
                
                # 保存到缓存
                if USE_WEATHER_CACHE:
                    save_weather_cache(time, VARIABLES, weather, coords)
                
                return weather, coords
            except Exception as e:
                print(f"⚠️ WB2 fetch failed (retry {k+1}/{MAX_RETRY}): {e}")
                _time.sleep(5)

        raise RuntimeError("WB2 fetch failed after max retries.")
    
    def calculate_detailed_metrics(self, predicted, actual):
        """计算详细的评估指标"""
        predicted_flat = predicted.flatten()
        actual_flat = actual.flatten()
        
        # 基本指标
        mse = mean_squared_error(actual_flat, predicted_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_flat, predicted_flat)
        
        # 相关系数
        correlation, _ = pearsonr(actual_flat, predicted_flat)
        
        # 平均绝对百分比误差 (MAPE)
        mape = np.mean(np.abs((actual_flat - predicted_flat) / (actual_flat + 1e-8))) * 100
        
        # 标准化RMSE (NRMSE)
        nrmse = rmse / (np.max(actual_flat) - np.min(actual_flat))
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'correlation': correlation,
            'nrmse': nrmse
        }


    def _get_observation(self, time, mses):

        weather_data, _ = self.get_cur_weather(time)
        return {"weather_data": weather_data, "model_mses": mses}

    def reset(self, seed=None, options=None):
        """重置环境到起始点，随机选择一个起始时间"""
        super().reset(seed=seed)
        
        # 计算日期范围内的总天数
        total_days = (self.end_date - self.start_date).days
        # 随机选择一个起始日期（确保有足够的时间进行预测）
        max_start_day = max(0, total_days - MAX_STEPS_PER_EPISODE)
        if max_start_day > 0:
            random_day = int(self.np_random.integers(0, max_start_day + 1))
        else:
            random_day = 0
        
        self.current_time = self.start_date + timedelta(days=random_day)
        self.step_count = 0
        
        # 初始MSEs为0
        initial_mses = np.zeros(NUM_BASE_MODELS, dtype=np.float32)
        
        observation = self._get_observation(self.current_time, initial_mses)
        info = {"start_time": self.current_time}
        
        return observation, info
        
    def _run_single_model_inference(self, name, model, current_time):
        """单个模型的推理任务（用于多线程并行）"""
        # 获取该模型所在的 GPU
        gpu_idx = self.model_devices.get(name, 0)
        device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
        
        # 尝试从缓存加载预测结果
        if USE_PREDICTION_CACHE:
            cached_forecast = load_cached_prediction(name, current_time)
            if cached_forecast is not None:
                print(f"📦 [{name}] Using cached prediction on cuda:{gpu_idx}")
                return name, cached_forecast
        
        # 运行模型推理
        print(f"🔄 [{name}] Running inference on cuda:{gpu_idx}...")
        model = model.to(device)
        model.eval()

        with torch.no_grad():
            io = ZarrBackend()
            _io = run.deterministic([current_time],
                                    PREDICT_TIME,
                                    model,
                                    self.data_source,
                                    io,
                                    device=device)

            # 提取当前实验所需的 4 个变量
            arrays = [_io[VARIABLES[i]][:, 1:, :, :] for i in range(len(VARIABLES))]
            forecast = np.stack(arrays, axis=2)

            if name != 'Aurora':
                forecast = forecast[:, :, :, :-1, :]
            
            # 保存完整预测（所有变量）到缓存
            if SAVE_FULL_PREDICTION:
                save_full_prediction_cache(name, current_time, _io)

        # 保存当前实验所需的 4 变量预测到缓存
        if USE_PREDICTION_CACHE:
            save_prediction_cache(name, current_time, forecast)

        torch.cuda.empty_cache()
        print(f"✅ [{name}] Inference completed on cuda:{gpu_idx}")
        return name, forecast

    def step(self, action):
        """执行一个时间步（多线程并行推理，双GPU）"""
        import numpy as np
        import torch

        forecasts = {}
        individual_metrics = {}
        ground_truth_data_list = []

        # ===== 1) 获取 Ground Truth =====
        for i in range(PREDICT_TIME):
            ground_truth_time = self.current_time + self.lead_time * (i + 1)
            ground_truth_data, _ = self.get_cur_weather(ground_truth_time)
            ground_truth_data = ground_truth_data.cpu().numpy()
            ground_truth_data_list.append(ground_truth_data)

        ground_truth_data = np.concatenate(ground_truth_data_list, axis=1)
        ground_truth_data = ground_truth_data[:, :, :, :-1, :]

        # ===== 2) 多线程并行推理 (双GPU) =====
        print(f"\n🚀 Parallel inference at {self.current_time} using {torch.cuda.device_count()} GPUs...")
        
        # 使用线程池并行执行模型推理
        with ThreadPoolExecutor(max_workers=len(self.base_models)) as executor:
            # 提交所有推理任务
            future_to_model = {
                executor.submit(self._run_single_model_inference, name, model, self.current_time): name
                for name, model in self.base_models.items()
            }
            
            # 收集结果
            for future in as_completed(future_to_model):
                model_name = future_to_model[future]
                try:
                    name, forecast = future.result()
                    forecasts[name] = forecast
                except Exception as e:
                    print(f"❌ [{model_name}] Inference failed: {e}")
                    raise

        # 计算各模型指标（按原始模型顺序）
        model_order = list(self.base_models.keys())
        for name in model_order:
            individual_metrics[name] = self.calculate_detailed_metrics(forecasts[name], ground_truth_data)
        
        print(f"✅ All {len(model_order)} models completed!")

        # ===== 3) 加权集成 =====
        ensemble_forecast = np.zeros_like(ground_truth_data)

        for i, name in enumerate(model_order):
            ensemble_forecast += action[i] * forecasts[name]
        # bias_weight = action[-1]
        # ensemble_forecast += bias_weight * BIAS
        ensemble_metrics = self.calculate_detailed_metrics(ensemble_forecast, ground_truth_data)

        # ===== 原始 reward =====
        ensemble_rmse = ensemble_metrics['rmse']
        #r_main = -ensemble_rmse
        # 1. 计算 sMAPE (公式 8)
        denominator = (np.abs(ensemble_forecast) + np.abs(ground_truth_data)) / 2.0
        # 防止除零
        smape_map = np.abs(ensemble_forecast - ground_truth_data) / (denominator + 1e-6)
        delta_t = np.mean(smape_map) 
        
        # 2. 分位数归一化 (公式 9)
        # 将当前的 delta_t 放入历史缓冲区以维持分布参考
        self.error_buffer.append(delta_t)
        if len(self.error_buffer) > 2000: # 保持最近2000条记录
            self.error_buffer.pop(0)
        
        # 计算分位数索引 tau (0 是最好, K 是最差)
        K = 100
        if len(self.error_buffer) < 20: # 初始阶段数据不足时
            r_main_norm = 0.0
        else:
            # 计算当前 delta_t 在历史中的百分位
            percentile = np.mean(np.array(self.error_buffer) <= delta_t)
            tau = int(percentile * K) # 映射到 {0, 1, ..., K}
            r_main_norm = 1 - 2 * (tau / K)




        # ===== 排序损失 =====
        rmse_list = np.array([individual_metrics[name]['rmse'] for name in model_order])
        # w = np.array(action)

        # rank_loss = 0.0
        # for i in range(len(rmse_list)):
        #     for j in range(len(rmse_list)):
        #         rank_loss += max(0, (rmse_list[i] - rmse_list[j]) * (w[i] - w[j]))

        # rank_loss = rank_loss / (len(rmse_list) ** 2)
        # r_rank = -rank_loss

        # 2. r_rank: 严格按公式 (10) 实现排名
        # 计算 ensemble_rmse 在所有专家中的排位 (0最强, N最弱)
        all_rmses = np.append(rmse_list, ensemble_rmse)
        rp = np.sum(rmse_list < ensemble_rmse)
        N = len(rmse_list)
        r_rank_norm = 1 - 2 * (rp / N)


        # ===== 集成改进奖励 =====
        best_single_rmse = rmse_list.min()
        r_gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)

        # ===== 权重 =====
        alpha = 1.0
        beta = 1
        gamma = 1

        # ===== Normalization =====
        # r_rank_norm 已在上面计算: r_rank_norm = 1 - 2 * (rp / N)
        r_gain_norm = r_gain
        
        reward = alpha * r_main_norm + beta * r_rank_norm + gamma * r_gain_norm

        # ===== 5) 时间推进 =====
        for _ in range(PREDICT_TIME):
            self.current_time += self.lead_time

        self.step_count += 1

        # ===== 6) individual_mses 保持与 BASE_MODELS 顺序一致 =====
        order_for_mses = BASE_MODELS if 'BASE_MODELS' in globals() else model_order
        individual_mses = np.array([individual_metrics[name]['rmse'] for name in order_for_mses],
                                dtype=np.float32)

        next_observation = self._get_observation(self.current_time, individual_mses)

        terminated = self.step_count >= MAX_STEPS_PER_EPISODE
        truncated = False

        info = {
            "ensemble_metrics": ensemble_metrics,
            "individual_metrics": individual_metrics,
            "ensemble_mse": ensemble_metrics['mse'],
            "individual_mses": individual_mses,
            "forecasts": forecasts,
            "ground_truth": ground_truth_data
        }

        return next_observation, reward, terminated, truncated, info

        # 假设 history_errors 是一个维护好的列表或 numpy 数组
    def get_r_main_norm(current_rmse, history_errors):
        if len(history_errors) < 10: # 样本不足时
            return 0.0
        # 计算当前值在历史中的百分位 (0表示最小, 1表示最大)
        quantile = np.mean(np.array(history_errors) <= current_rmse)
        # 映射到 [1, -1]: 误差越小(quantile近0), 奖励越高(近1)
        return 1 - 2 * quantile

    def get_r_rank_norm(ensemble_rmse, rmse_list):
        N = len(rmse_list)
        # 计算比集成误差小的专家有多少个
        rp = np.sum(rmse_list < ensemble_rmse) 
        # 映射到 [-1, 1]: rp=0(第一名) -> 1.0; rp=N(最后一名) -> -1.0
        return 1 - 2 * (rp / N)

    def get_r_gain_norm(ensemble_rmse, best_single_rmse, threshold=0.05):
        # 计算改进百分比
        gain = (best_single_rmse - ensemble_rmse) / (best_single_rmse + 1e-6)
        # 将 gain 缩放到 [-1, 1], 假设改进 threshold(5%) 就能拿到 1.0 的奖励
        return np.clip(gain / threshold, -1, 1)
            
    def close(self):
        print("Closing WeatherEnv.")