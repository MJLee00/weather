#!/bin/bash
# run_all_variables.sh
# 批量运行四个变量的单变量训练脚本
#
# 使用方法:
#   1. 串行运行（一个接一个）:
#      bash run_all_variables.sh
#
#   2. 并行运行（同时运行四个）:
#      bash run_all_variables.sh --parallel
#
#   3. 后台运行:
#      nohup bash run_all_variables.sh > run_all.log 2>&1 &
#
# 前提条件:
#   - predictions_cache/ 目录中已存在所有模型的预测缓存
#   - weather_cache/ 目录中已存在所有需要的天气数据缓存

set -e


cd "$(dirname "$0")"

# 定义变量列表
VARIABLES=("t850" "z500" "v925" "u850")

# 创建日志目录
LOG_DIR="./training_logs"
mkdir -p "$LOG_DIR"

# 获取当前时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "=============================================="
echo "🌤️  Starting Batch Training for All Variables"
echo "=============================================="
echo "Variables: ${VARIABLES[*]}"
echo "Timestamp: $TIMESTAMP"
echo "Log Directory: $LOG_DIR"
echo "=============================================="

# 检查是否并行运行
if [[ "$1" == "--parallel" ]] || [[ "$1" == "-p" ]]; then
    echo "Mode: PARALLEL (all variables simultaneously)"
    echo "=============================================="
    
    # 并行运行所有变量
    for var in "${VARIABLES[@]}"; do
        log_file="$LOG_DIR/${var}_${TIMESTAMP}.log"
        echo "Starting training for $var (log: $log_file)"
        python main_cached_single_var.py --variable "$var" > "$log_file" 2>&1 &
    done
    
    echo ""
    echo "All training jobs started in background."
    echo "Use 'jobs' or 'ps aux | grep python' to check status."
    echo "Use 'tail -f $LOG_DIR/<var>_$TIMESTAMP.log' to view logs."
    
    # 等待所有后台进程完成
    wait
    
    echo ""
    echo "=============================================="
    echo "✅ All parallel training jobs completed!"
    echo "=============================================="
    
else
    echo "Mode: SEQUENTIAL (one variable at a time)"
    echo "=============================================="
    
    # 串行运行所有变量
    for var in "${VARIABLES[@]}"; do
        log_file="$LOG_DIR/${var}_${TIMESTAMP}.log"
        
        echo ""
        echo "----------------------------------------------"
        echo "🚀 Starting training for variable: $var"
        echo "   Log file: $log_file"
        echo "----------------------------------------------"
        
        # 运行训练并保存日志（同时输出到终端）
        python main_cached_single_var.py --variable "$var" 2>&1 | tee "$log_file"
        
        echo ""
        echo "✅ Completed training for: $var"
        echo "----------------------------------------------"
    done
    
    echo ""
    echo "=============================================="
    echo "✅ All sequential training jobs completed!"
    echo "=============================================="
fi

echo ""
echo "Summary of log files:"
for var in "${VARIABLES[@]}"; do
    log_file="$LOG_DIR/${var}_${TIMESTAMP}.log"
    if [[ -f "$log_file" ]]; then
        echo "  - $var: $log_file"
    fi
done
echo ""
